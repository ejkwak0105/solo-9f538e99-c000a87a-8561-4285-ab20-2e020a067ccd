"""Edge QC classifier inference service with two-process hot model swapping.

Public surface (see ``/docs``):

* ``POST /infer``            -- classify a feature vector with a client timeout
* ``POST /admin/models``     -- upload a classifier artifact and hot-swap it in
* ``GET  /admin/versions``   -- version registry
* ``GET  /admin/status``     -- active version, in-flight counts, process states
* ``GET  /infer/{id}/verify``-- replay a recorded decision with archived weights
* ``GET  /admin/inferences`` -- recent durable decision records
* ``GET  /healthz``          -- liveness

The invariants live in ``app/process_manager.py``.  In short: every model
version runs in its own OS process, at most two such processes exist at once,
requests are pinned to the version active at admission, and a retired version
only releases its slot once every inference it actually accepted has finished
inside its worker -- regardless of whether the client is still waiting.

The traceability invariants live in ``app/audit.py``: the exact candidate bytes
are archived (content-addressed, fsynced) before a process is started, the
worker must report the SHA-256 of the file it actually loaded, and every
successful inference is durably recorded before the API reports success.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.audit import (
    STATUS_ARTIFACT_DIGEST_MISMATCH,
    STATUS_ARTIFACT_INVALID,
    STATUS_ARTIFACT_MISSING,
    STATUS_CONSISTENT,
    STATUS_PREDICTION_MISMATCH,
    STATUS_RECORD_INCOMPLETE,
    STATUS_RECORD_MISSING,
    AuditError,
    AuditStore,
    make_record,
)
from app.models import (
    ModelValidationError,
    VERSION_RE,
    load_model,
    save_artifact,
    validate_artifact,
)
from app.process_manager import (
    STATE_DRAINING,
    STATE_IDLE,
    VERSION_ACTIVE,
    VERSION_FAILED,
    VERSION_LOADING,
    VERSION_RETIRED,
    FeatureMismatch,
    NoActiveModel,
    NoCapacity,
    Registry,
    SwapConflict,
    WorkerHandle,
)

logger = logging.getLogger("qc.service")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
MODEL_DIR = DATA_DIR / "models"
STAGING_DIR = DATA_DIR / "staging"
WORK_DIR = DATA_DIR / "workers"
# Durable audit trail: one record per successful inference plus a
# content-addressed archive of the exact weights each version served.
AUDIT_DIR = Path(os.environ.get("AUDIT_DIR", str(DATA_DIR / "audit")))
DEFAULT_TIMEOUT_MS = int(os.environ.get("DEFAULT_INFER_TIMEOUT_MS", "5000"))
MAX_TIMEOUT_MS = 600_000
# How long an upload may wait for a draining slot to be released before 429.
SWAP_WAIT_SECONDS = float(os.environ.get("SWAP_WAIT_SECONDS", "3"))
# How long shutdown waits for accepted inference to finish before killing workers.
SHUTDOWN_GRACE_SECONDS = float(os.environ.get("SHUTDOWN_GRACE_SECONDS", "20"))


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class InferRequest(BaseModel):
    features: List[float] = Field(..., description="Feature vector for the classifier")
    timeout_ms: Optional[int] = Field(
        None,
        ge=1,
        le=MAX_TIMEOUT_MS,
        description=(
            "How long the client is willing to wait, in milliseconds. On expiry the "
            "API returns 504; the model process keeps computing to completion."
        ),
    )
    timeout_seconds: Optional[float] = Field(
        None,
        gt=0,
        le=MAX_TIMEOUT_MS / 1000.0,
        description=(
            "Same as timeout_ms, expressed in seconds (e.g. 0.2). If both are "
            "provided, timeout_ms wins."
        ),
    )
    slow_ms: int = Field(
        0,
        ge=0,
        le=600_000,
        description=(
            "Demo hook: ask the model process to spend this long on the computation "
            "before scoring. Use with a small timeout_ms to demonstrate the 504 / "
            "drain behaviour."
        ),
    )

    @field_validator("features")
    @classmethod
    def _features_present(cls, value: List[float]) -> List[float]:
        if not value:
            raise ValueError("features must contain at least one value")
        return value


class InferResponse(BaseModel):
    version: str
    label: str
    score: float
    inference_id: str
    elapsed_ms: float
    model_sha256: str = Field(
        ...,
        description=(
            "SHA-256 of the exact model file bytes the model process loaded to "
            "produce this decision; the same value is stored in the audit record."
        ),
    )


class TimeoutResponse(BaseModel):
    detail: Dict[str, Any]


class ModelUpload(BaseModel):
    version: str = Field(..., description="Unique version id, e.g. 'v3'")
    weights: List[List[float]] = Field(..., description="(n_classes x n_features) matrix")
    bias: List[float] = Field(..., description="Bias vector of length n_classes")
    labels: List[str] = Field(..., description="Class label for each weight row")
    test_features: Optional[List[float]] = Field(
        None,
        description="Vector used for the pre-activation smoke test; defaults to all zeros",
    )
    expected_active_version: Optional[str] = Field(
        None,
        description=(
            "Optimistic-concurrency guard: swap only if this is still the active "
            "version. Of concurrent swaps away from the same old version at most "
            "one succeeds."
        ),
    )
    slow_load_ms: int = Field(
        0,
        ge=0,
        le=60_000,
        description="Demo hook: delay worker readiness to observe the old version serving.",
    )
    simulate_load_failure: bool = Field(
        False,
        description="Demo hook: make the worker report a load failure after starting.",
    )


class SlotView(BaseModel):
    slot_id: str
    version: Optional[str]
    process_state: str
    pid: Optional[int]
    in_flight: int
    accepted: int
    completed: int
    alive: Optional[bool]


class StatusView(BaseModel):
    active_version: Optional[str]
    version: Optional[str]
    total_in_flight: int
    total_accepted: int
    total_completed: int
    slots_in_use: int
    capacity: int
    slots: List[SlotView]
    versions: List[Dict[str, Any]]


class SwapResult(BaseModel):
    version: str
    previous_version: Optional[str]
    slot_id: str
    state: str
    process_state: str
    pid: Optional[int]
    activated_at: float
    test_label: str
    load_seconds: float
    model_sha256: str = Field(
        ...,
        description=(
            "Digest reported by the model process for the file it actually "
            "loaded; verified against the archived artifact the API stored."
        ),
    )
    artifact_sha256: str = Field(
        ..., description="Digest of the archived artifact kept for replay verification."
    )
    artifact_path: str = Field(..., description="Durable archive path of the accepted artifact.")


class VerifyNotFound(BaseModel):
    detail: Dict[str, Any]


# HTTP status codes offered for each verification outcome.  ``consistent`` and
# ``prediction_mismatch`` are definitive answers about an existing record, so
# both are 200 (the body's ``status``/``ok`` carries the verdict); a missing
# record or missing/altered archived weights make a re-check impossible, so
# they are 404 / 409.  All bodies share one shape.
VERIFY_STATUS_CODES = {
    STATUS_CONSISTENT: 200,
    STATUS_PREDICTION_MISMATCH: 200,
    STATUS_RECORD_MISSING: 404,
    STATUS_RECORD_INCOMPLETE: 409,
    STATUS_ARTIFACT_MISSING: 409,
    STATUS_ARTIFACT_DIGEST_MISMATCH: 409,
    STATUS_ARTIFACT_INVALID: 409,
}


class VerifyResult(BaseModel):
    inference_id: str
    ok: bool
    status: str
    detail: str
    record: Optional[Dict[str, Any]]
    replay: Optional[Dict[str, Any]]
    artifact_sha256: Optional[str] = None
    actual_sha256: Optional[str] = None


class AuditRecordView(BaseModel):
    inference_id: str
    accepted_version: str
    features: List[float]
    label: str
    score: float
    model_sha256: str
    created_at: float
    elapsed_ms: Optional[float] = None


# ---------------------------------------------------------------------------
# Inference service
# ---------------------------------------------------------------------------


class InferenceService:
    def __init__(self) -> None:
        self.manager: Any = None
        self.registry: Registry
        self.handles: Dict[str, WorkerHandle] = {}
        self.client: Optional[httpx.AsyncClient] = None
        self.audit = AuditStore(AUDIT_DIR)
        self._drain_task: Optional[asyncio.Task] = None
        self._closing = False
        self._draining: set[str] = set()
        self._background: set[asyncio.Task] = set()
        self._swap_lock = asyncio.Lock()  # serialises swaps inside this process
        self._lock_file: Any = None

    # -- lifecycle -------------------------------------------------------
    async def startup(self) -> None:
        for path in (DATA_DIR, MODEL_DIR, STAGING_DIR, WORK_DIR):
            path.mkdir(parents=True, exist_ok=True)
        self.audit.ensure_dirs()
        self._lock_file = open(DATA_DIR / "api.lock", "a+")
        try:
            import fcntl

            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # pragma: no cover - non-POSIX
            pass
        except OSError as exc:
            raise RuntimeError(
                "another API process already owns this data directory; the "
                "service must run as a single process so the two-slot budget "
                "has a single owner"
            ) from exc
        self.manager = _new_manager()
        self.registry = Registry(self.manager)
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=None, write=None, pool=None),
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=128),
        )
        self._drain_task = asyncio.create_task(self._drain_loop())
        bootstrap_version = os.environ.get("BOOTSTRAP_VERSION")
        bootstrap_model = os.environ.get("BOOTSTRAP_MODEL")
        if bootstrap_version and bootstrap_model and Path(bootstrap_model).is_file():
            try:
                await self.swap_in_path(
                    version=bootstrap_version,
                    source_path=bootstrap_model,
                    expected_active=None,
                    test_features=None,
                    slow_load_ms=0,
                    simulate_load_failure=False,
                )
                logger.info("bootstrapped model %s", bootstrap_version)
            except Exception:
                logger.exception(
                    "bootstrap model %s failed; service starts without a model",
                    bootstrap_version,
                )

    async def shutdown(self) -> None:
        self._closing = True
        if self._drain_task is not None:
            self._drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._drain_task
            self._drain_task = None
        # Let accepted inference settle so no in-flight work is killed halfway
        # and no worker is left orphaned.  Bounded so shutdown cannot hang.
        if self._background:
            logger.info("waiting for %d in-flight inference call(s)", len(self._background))
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*self._background, return_exceptions=True),
                    timeout=SHUTDOWN_GRACE_SECONDS,
                )
        for task in list(self._background):
            task.cancel()
        for handle in list(self.handles.values()):
            await asyncio.to_thread(handle.stop, 5.0)
        self.handles.clear()
        if self.client is not None:
            await self.client.aclose()
            self.client = None
        if self.manager is not None:
            with contextlib.suppress(Exception):
                self.manager.shutdown()
            self.manager = None
        if self._lock_file is not None:
            with contextlib.suppress(Exception):
                self._lock_file.close()
            self._lock_file = None

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _artifact_path(version: str) -> Path:
        return MODEL_DIR / f"{version}.json"

    def _persist_artifact(self, version: str, source_path: str) -> None:
        """Copy the promoted artifact into the durable per-version location.

        Kept for bootstrap convenience only; audit records never reference this
        mutable path.  Replay verification always uses the content-addressed
        archive written before activation.
        """
        target = self._artifact_path(version)
        tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
        with open(source_path, "rb") as src, open(tmp, "wb") as dst:
            dst.write(src.read())
        os.replace(tmp, target)

    def _archive_source(self, version: str, source_path: str) -> str:
        """Durably archive the candidate bytes before any process is started.

        No activation may rely on weights that are not archived: if this
        fails the upload fails, with the current version untouched.
        """
        try:
            with open(source_path, "rb") as src:
                data = src.read()
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "artifact_unavailable",
                    "message": f"cannot read candidate artifact: {exc}",
                },
            ) from exc
        try:
            digest = self.audit.archive_artifact_bytes(data)
        except AuditError as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "artifact_archive_failed",
                    "message": (
                        f"candidate weights could not be durably archived, so "
                        f"version {version!r} was not activated: {exc}"
                    ),
                    "active_version": self.registry.active_version(),
                },
            ) from exc
        return digest

    async def _reserve_slot(self, version: str) -> str:
        """Reserve a process slot for a candidate, waiting briefly for a drain.

        A slot that is draining with zero in-flight work is about to be freed
        by the drain loop; waiting a couple of seconds avoids spurious 429s
        without ever exceeding two processes.  If the drain is held up by real
        in-flight work the wait expires and the caller gets 429.
        """
        deadline = time.monotonic() + SWAP_WAIT_SECONDS
        while True:
            try:
                return self.registry.reserve_any_slot(version)
            except SwapConflict as exc:
                # e.g. the version id was registered concurrently, or a retry
                # of a failed id raced a live one.
                raise HTTPException(
                    status_code=409,
                    detail={"error": "version_exists", "message": str(exc)},
                ) from exc
            except NoCapacity as exc:
                if time.monotonic() >= deadline:
                    raise HTTPException(
                        status_code=429,
                        detail={
                            "error": "capacity_exhausted",
                            "message": str(exc),
                            "active_version": self.registry.active_version(),
                        },
                        headers={"Retry-After": "1"},
                    ) from exc
                await asyncio.sleep(0.05)

    async def _salvage_candidate(
        self, version: str, handle: WorkerHandle, reason: str
    ) -> None:
        """Stop a failed candidate, wait for exit, then free its slot."""
        self.handles.pop(version, None)
        await asyncio.to_thread(handle.stop, 5.0)
        self.registry.fail_candidate(version, reason)
        logger.warning("candidate %s failed: %s", version, reason)

    async def _test_candidate(
        self, version: str, test_features: Optional[List[float]]
    ) -> Dict[str, Any]:
        handle = self.handles[version]
        # Test against the exact artifact file this candidate process loaded,
        # not a shared per-version path (concurrent uploads use staged files).
        artifact = load_model(handle.model_path, version=version)
        features = (
            list(test_features)
            if test_features is not None
            else [0.0] * artifact.n_features
        )
        if len(features) != artifact.n_features:
            raise RuntimeError(
                f"test_features must have {artifact.n_features} values, got {len(features)}"
            )
        assert self.client is not None
        resp = await self.client.post(
            handle.inference_url(),
            json={"features": features},
            timeout=httpx.Timeout(10.0),
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"candidate smoke test failed with HTTP {resp.status_code}: {resp.text[:300]}"
            )
        body = resp.json()
        if body.get("version") != version:
            raise RuntimeError("candidate reported a mismatched version")
        if body.get("label") not in artifact.labels:
            raise RuntimeError("candidate returned a label outside the label set")
        return body

    # -- swap ------------------------------------------------------------
    async def swap_in_path(
        self,
        version: str,
        source_path: str,
        expected_active: Optional[str],
        test_features: Optional[List[float]],
        slow_load_ms: int,
        simulate_load_failure: bool,
    ) -> SwapResult:
        """Load a candidate in a fresh process, smoke-test it, then promote it.

        The old version keeps serving until the promotion is a single atomic
        registry operation.  On any failure the candidate is stopped, its slot
        freed, and the old version is left untouched.
        """
        # Snapshot the active version *before* waiting on the in-process swap
        # lock.  ``expected_active`` replaces the snapshot when the caller
        # supplies one.  Competing swaps therefore carry the same old version,
        # and the registry claim (keyed by that version) lets exactly one win.
        observed = (
            expected_active
            if expected_active is not None
            else self.registry.active_version()
        )
        # Fail fast on a known-live version id before taking the swap claim, so
        # the common duplicate-upload case never disturbs the claim table.
        existing = self.registry.version_info(version)
        if existing is not None and existing["state"] != VERSION_FAILED:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "version_exists",
                    "message": f"version {version!r} already exists ({existing['state']})",
                },
            )
        token = uuid.uuid4().hex
        # Claim outside the in-process lock so that a second swap observing the
        # same old version fails immediately instead of queueing behind the
        # first (which may be slow to load) and then failing anyway.
        try:
            old_version = self.registry.begin_swap(observed, token)
        except SwapConflict as exc:
            raise HTTPException(
                status_code=409,
                detail={"error": "swap_conflict", "message": str(exc)},
            ) from exc

        async with self._swap_lock:
            slot_id: Optional[str] = None
            handle: Optional[WorkerHandle] = None
            committed = False
            artifact_sha256: Optional[str] = None
            try:
                # Archive the exact bytes first and bind them to this candidate.
                # The worker must report this digest from the file it loaded;
                # otherwise activation is refused.  A candidate whose original
                # weights are not durably archived is never activated.
                artifact_sha256 = await asyncio.to_thread(
                    self._archive_source, version, source_path
                )

                # Re-check under the lock: a concurrent request may have
                # registered this version while we waited.
                slot_id = await self._reserve_slot(version)
                self.registry.set_artifact(
                    version,
                    artifact_sha256,
                    str(self.audit.artifact_path(artifact_sha256)),
                )

                handle = WorkerHandle(
                    slot_id=slot_id,
                    version=version,
                    model_path=source_path,
                    work_dir=str(WORK_DIR),
                    expected_sha256=artifact_sha256,
                )
                self.handles[version] = handle
                handle.spawn(
                    slow_load_ms=slow_load_ms,
                    simulate_load_failure=simulate_load_failure,
                )
                self.registry.set_pid(version, handle.pid or -1)

                load_timeout = 30.0 + max(0, slow_load_ms) / 1000.0
                try:
                    ready = await asyncio.to_thread(handle.wait_ready, load_timeout)
                except Exception as exc:
                    await self._salvage_candidate(version, handle, str(exc))
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "candidate_load_failed",
                            "message": str(exc),
                            "fallback_version": self.registry.active_version(),
                        },
                    ) from exc
                if not ready.get("ok"):
                    reason = str(ready.get("error") or "worker reported load failure")
                    await self._salvage_candidate(version, handle, reason)
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "candidate_load_failed",
                            "message": reason,
                            "fallback_version": self.registry.active_version(),
                        },
                    )
                # Defence in depth: the digest check already happened inside
                # wait_ready, but never promote on an unverified digest.
                reported = ready.get("model_sha256")
                if reported != artifact_sha256:
                    reason = (
                        "model digest mismatch: worker loaded "
                        f"{reported!r}, archived artifact is {artifact_sha256}"
                    )
                    await self._salvage_candidate(version, handle, reason)
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "candidate_digest_mismatch",
                            "message": reason,
                            "expected_sha256": artifact_sha256,
                            "reported_sha256": reported,
                            "fallback_version": self.registry.active_version(),
                        },
                    )
                if ready.get("n_features") is not None:
                    self.registry.set_model_shape(
                        version,
                        int(ready["n_features"]),
                        int(ready.get("n_classes", 0)),
                    )

                try:
                    test_body = await self._test_candidate(version, test_features)
                except Exception as exc:
                    await self._salvage_candidate(
                        version, handle, f"smoke test failed: {exc}"
                    )
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "candidate_test_failed",
                            "message": str(exc),
                            "fallback_version": self.registry.active_version(),
                        },
                    ) from exc

                self.registry.mark_candidate_tested(version)
                try:
                    self.registry.commit_swap(version, old_version, token)
                except SwapConflict as exc:
                    await self._salvage_candidate(version, handle, str(exc))
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "error": "swap_conflict",
                            "message": str(exc),
                            "active_version": self.registry.active_version(),
                        },
                    ) from exc
                committed = True
                # Keep a convenience copy under models/<version>.json for
                # bootstrap reloads.  It is never used for replay: records
                # reference the immutable content-addressed archive instead.
                try:
                    self._persist_artifact(version, source_path)
                except Exception:
                    logger.exception("failed to persist artifact for %s", version)

                new_info = self.registry.version_info(version)
                assert new_info is not None
                logger.info(
                    "activated model %s in %s (previous=%s, pid=%s, sha256=%s)",
                    version,
                    slot_id,
                    old_version,
                    handle.pid,
                    artifact_sha256,
                )
                return SwapResult(
                    version=version,
                    previous_version=old_version,
                    slot_id=slot_id,
                    state=new_info["state"],
                    process_state=new_info["process_state"],
                    pid=handle.pid,
                    activated_at=float(new_info["activated_at"]),
                    test_label=test_body["label"],
                    load_seconds=float(ready.get("load_seconds", 0.0)),
                    model_sha256=reported,
                    artifact_sha256=artifact_sha256,
                    artifact_path=str(self.audit.artifact_path(artifact_sha256)),
                )
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception("swap of %s failed", version)
                raise HTTPException(
                    status_code=500,
                    detail={"error": "swap_failed", "message": str(exc)},
                ) from exc
            finally:
                if not committed:
                    if handle is not None and version in self.handles:
                        await self._salvage_candidate(version, handle, "swap aborted")
                    elif slot_id is not None:
                        self.registry.fail_candidate(version, "swap aborted")
                self.registry.end_swap(old_version, token)

    # -- draining --------------------------------------------------------
    async def _drain_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(0.05)
                await self.drain_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("drain loop error")

    async def drain_once(self) -> None:
        snapshot = self.registry.snapshot()
        for version, info in snapshot["versions"].items():
            handle = self.handles.get(version)
            # Unexpected worker death: a crashed worker cannot be part of the
            # two-process budget any more, but its slot must still be reclaimed
            # so the machine does not appear full forever.
            if handle is not None and not handle.alive():
                self._reap_dead_worker(version, info)

            if info["state"] not in (VERSION_RETIRED, VERSION_FAILED):
                continue
            if info["process_state"] not in (STATE_DRAINING, STATE_IDLE):
                continue
            slot = next(
                (s for s in snapshot["slots"] if s["slot_id"] == info["slot_id"]),
                None,
            )
            if slot is None or slot["version"] != version:
                continue
            if version in self._draining:
                continue
            # The drain gate: only stop the process once no accepted request
            # is still running inside it.
            if self.registry.version_in_flight(version) > 0:
                continue
            self._draining.add(version)
            try:
                if handle is not None:
                    await asyncio.to_thread(handle.stop, 10.0)
                    await asyncio.to_thread(handle.wait_exit, 10.0)
                released = self.registry.release_slot(
                    slot["slot_id"], version, process_exited=True
                )
                if released:
                    self.handles.pop(version, None)
                    logger.info("drained %s; slot %s released", version, slot["slot_id"])
            except Exception:
                logger.exception("failed to drain %s", version)
            finally:
                self._draining.discard(version)

    def _reap_dead_worker(self, version: str, info: Dict[str, Any]) -> None:
        """Reclaim bookkeeping for a worker process that died unexpectedly."""
        self.handles.pop(version, None)
        if info["state"] in (VERSION_ACTIVE, VERSION_LOADING):
            self.registry.settle_dead_worker(version)
            if self.registry.fail_active(version, "worker process exited unexpectedly"):
                logger.error("active model %s died; service has no active model", version)
        elif info["state"] in (VERSION_RETIRED, VERSION_FAILED):
            self.registry.settle_dead_worker(version)
            with contextlib.suppress(Exception):
                self.registry.release_slot(info["slot_id"], version, process_exited=True)

    # -- inference -------------------------------------------------------
    async def infer(
        self, features: List[float], timeout_ms: int, slow_ms: int = 0
    ) -> InferResponse:
        try:
            version, _slot_id = self.registry.accept_work(len(features))
        except FeatureMismatch as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "feature_dimension_mismatch",
                    "message": str(exc),
                    "version": exc.version,
                    "expected_features": exc.expected,
                    "received_features": len(features),
                },
            ) from exc
        except NoActiveModel as exc:
            raise HTTPException(
                status_code=503,
                detail={"error": "no_active_model", "message": str(exc)},
            ) from exc

        handle = self.handles.get(version)
        if handle is None:  # pragma: no cover - registry/handle invariant
            self.registry.complete_work(version)
            raise HTTPException(
                status_code=503,
                detail={"error": "worker_missing", "message": f"worker for {version} is gone"},
            )
        # The digest this version must report.  Pinned with the version at
        # admission, so it describes the weights this request is served by.
        expected_sha256 = handle.reported_sha256
        if not expected_sha256:  # pragma: no cover - handle is ready before admit
            self.registry.complete_work(version)
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "model_digest_unknown",
                    "message": f"version {version!r} has no verified model digest",
                },
            )

        payload: Dict[str, Any] = {"features": features, "request_token": uuid.uuid4().hex}
        if slow_ms:
            payload["slow_ms"] = slow_ms
        inference_id = uuid.uuid4().hex

        # Shield the worker call from this request's timeout/cancellation.  The
        # in-flight counter must only clear when the model process is actually
        # done; a 504 or disconnected client must not fake completion.
        task = asyncio.create_task(
            self._proxy_inference(version, handle, payload, expected_sha256)
        )
        self._background.add(task)
        task.add_done_callback(self._background.discard)

        started = time.perf_counter()
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout_ms / 1000.0)
        except asyncio.TimeoutError:
            elapsed = (time.perf_counter() - started) * 1000.0
            logger.warning(
                "inference on %s exceeded %dms (request %s); worker continues",
                version,
                timeout_ms,
                inference_id,
            )
            raise HTTPException(
                status_code=504,
                detail={
                    "error": "inference_timeout",
                    "version": version,
                    "inference_id": inference_id,
                    "timeout_ms": timeout_ms,
                    "elapsed_ms": round(elapsed, 3),
                    "note": (
                        "The client stopped waiting, but the model process continues "
                        "the computation; its slot is not released until that work "
                        "actually finishes.  The result is not recorded because no "
                        "success was returned; query by inference_id will report "
                        "record_missing."
                    ),
                },
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "worker_unreachable",
                    "version": version,
                    "message": str(exc),
                },
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=502,
                detail={"error": "worker_error", "version": version, "message": str(exc)},
            ) from exc

        elapsed = (time.perf_counter() - started) * 1000.0
        # The record is durable before success is reported.  If it cannot be
        # persisted the request fails (never a half-written record) and the
        # caller can retry; the worker's slot has already been released by the
        # proxy's ``finally``, so this is not holding the drain gate.
        try:
            record = make_record(
                inference_id=inference_id,
                accepted_version=version,
                features=features,
                label=str(result["label"]),
                score=float(result["score"]),
                model_sha256=expected_sha256,
                elapsed_ms=elapsed,
            )
            await asyncio.to_thread(self.audit.write_record, record)
        except (AuditError, ValueError, TypeError) as exc:
            logger.error("inference %s not recorded: %s", inference_id, exc)
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "audit_write_failed",
                    "version": version,
                    "inference_id": inference_id,
                    "message": (
                        "the decision could not be durably recorded, so it is not "
                        f"reported as successful: {exc}"
                    ),
                },
            ) from exc

        return InferResponse(
            version=version,
            label=result["label"],
            score=float(result["score"]),
            inference_id=inference_id,
            elapsed_ms=round(elapsed, 3),
            model_sha256=expected_sha256,
        )

    async def _proxy_inference(
        self,
        version: str,
        handle: WorkerHandle,
        payload: Dict[str, Any],
        expected_sha256: str,
    ) -> Dict[str, Any]:
        try:
            assert self.client is not None
            resp = await self.client.post(handle.inference_url(), json=payload)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"worker {version} returned HTTP {resp.status_code}: {resp.text[:300]}"
                )
            body = resp.json()
            # The decision is only trustworthy if the process that produced it
            # says it loaded exactly the bytes the API archived for this version.
            if body.get("model_sha256") != expected_sha256:
                raise RuntimeError(
                    f"worker {version} reported model digest "
                    f"{body.get('model_sha256')!r}, expected {expected_sha256!r}"
                )
            if body.get("version") != version:
                raise RuntimeError(
                    f"worker answered as version {body.get('version')!r}, expected {version!r}"
                )
            if body.get("request_token") != payload.get("request_token"):
                raise RuntimeError("worker response did not match the request token")
            return body
        finally:
            # Runs once, when the worker call actually settles.  This is the
            # only place a request leaves the drain gate.
            self.registry.complete_work(version)

    # -- status ----------------------------------------------------------
    def status(self) -> StatusView:
        snapshot = self.registry.snapshot()
        slots: List[SlotView] = []
        total_in_flight = 0
        total_accepted = 0
        total_completed = 0
        active = snapshot["active_version"]
        for slot in snapshot["slots"]:
            handle = self.handles.get(slot["version"]) if slot["version"] else None
            alive = handle.alive() if handle is not None else None
            total_in_flight += int(slot["in_flight"])
            total_accepted += int(slot["accepted"])
            total_completed += int(slot["completed"])
            slots.append(
                SlotView(
                    slot_id=slot["slot_id"],
                    version=slot["version"],
                    process_state=slot["process_state"],
                    pid=slot["pid"],
                    in_flight=int(slot["in_flight"]),
                    accepted=int(slot["accepted"]),
                    completed=int(slot["completed"]),
                    alive=alive,
                )
            )
        return StatusView(
            active_version=active,
            version=active,
            total_in_flight=total_in_flight,
            total_accepted=total_accepted,
            total_completed=total_completed,
            slots_in_use=snapshot["slots_in_use"],
            capacity=snapshot["capacity"],
            slots=slots,
            versions=sorted(
                snapshot["versions"].values(), key=lambda v: v.get("created_at", 0)
            ),
        )


def _new_manager() -> Any:
    """Create the registry manager, preferring ``fork`` on POSIX.

    The manager server is started once during startup, before the API handles
    requests; using ``fork`` avoids re-importing the uvicorn entry point in a
    spawned child.  On platforms without ``fork`` the default context is used.
    """
    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:  # pragma: no cover - Windows / spawn-only platforms
        ctx = multiprocessing.get_context()
    return ctx.Manager()


service = InferenceService()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    await service.startup()
    try:
        yield
    finally:
        await service.shutdown()


app = FastAPI(
    title="Edge QC Classifier Inference Service",
    version="1.0.0",
    description=(
        "Linear classifier inference with live model replacement on an edge QC "
        "machine that can host at most **two model processes**.\n\n"
        "* `POST /admin/models` uploads `weights`, `bias` and `labels`; the new "
        "version is loaded in a free process, smoke-tested, then promoted. The "
        "old version keeps serving during load and keeps serving if the new one "
        "fails.\n"
        "* `POST /infer` returns the top-scoring label and the version. Requests "
        "are pinned to the version active when accepted. `timeout_ms` (or "
        "`timeout_seconds`) bounds the *client wait only*: on expiry you get 504 "
        "while the worker keeps working and keeps its slot.\n"
        "* `GET /admin/status` shows the active version, in-flight counts and each "
        "process slot's state (`loading` / `active` / `draining` / `idle`).\n"
        "* Every successful `POST /infer` is durably recorded *before* it is "
        "returned (id, accepted version, features, label, score and the SHA-256 of "
        "the model file the process actually loaded). "
        "`GET /infer/{inference_id}/verify` replays that decision with the "
        "archived original weights and reports `consistent`, "
        "`prediction_mismatch`, `record_missing`, `record_incomplete`, "
        "`artifact_missing`, `artifact_digest_mismatch` or `artifact_invalid`.\n\n"
        "**Demos**\n"
        "- Slow inference: `POST /infer` with `slow_ms: 3000`, `timeout_ms: 200`, "
        "then watch `/admin/status` and try uploading another version: while the "
        "drained version still works, only one slot is free.\n"
        "- Load failure: upload with `simulate_load_failure: true` (or malformed "
        "weights). You get 502 and the old version remains active.\n"
        "- Capacity: trigger a slow in-flight request, swap once, then try a third "
        "upload -> 429 until the slow work finishes and the slot is released.\n"
        "- Traceability: infer (note `inference_id`), swap versions, then "
        "`GET /infer/<id>/verify` -> `consistent`. Delete a record file or the "
        "archived artifact under `/data/audit` and call it again to see the "
        "distinct failure statuses."
    ),
    lifespan=lifespan,
)


@app.get("/healthz", tags=["ops"], summary="Liveness probe")
def healthz() -> Dict[str, Any]:
    active = service.registry.active_version()
    return {"ok": True, "active_version": active}


@app.post(
    "/infer",
    response_model=InferResponse,
    responses={
        504: {
            "model": TimeoutResponse,
            "description": "Client timeout; the worker keeps computing and holds its slot.",
        },
        503: {"description": "No active model"},
        502: {"description": "Worker unreachable or errored"},
    },
    tags=["inference"],
    summary="Classify a feature vector",
)
async def infer(req: InferRequest) -> InferResponse:
    if req.timeout_ms is not None:
        timeout_ms = req.timeout_ms
    elif req.timeout_seconds is not None:
        timeout_ms = max(1, int(round(req.timeout_seconds * 1000)))
    else:
        timeout_ms = DEFAULT_TIMEOUT_MS
    return await service.infer(req.features, timeout_ms, req.slow_ms)


@app.post(
    "/admin/models",
    response_model=SwapResult,
    status_code=201,
    responses={
        409: {"description": "Version exists or swap conflict / stale expectation"},
        429: {"description": "Both model process slots are still occupied"},
        502: {"description": "Candidate load or smoke test failed; old version kept"},
        422: {"description": "Artifact is structurally invalid"},
    },
    tags=["admin"],
    summary="Upload a classifier and hot-swap it in",
)
async def upload_model(payload: ModelUpload) -> SwapResult:
    if not VERSION_RE.match(payload.version):
        raise HTTPException(
            status_code=422,
            detail="version must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
        )
    try:
        validate_artifact(payload.model_dump())
    except ModelValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "invalid_artifact", "message": str(exc)},
        ) from exc

    target = STAGING_DIR / f"{payload.version}-{uuid.uuid4().hex[:12]}.json"
    try:
        save_artifact(str(target), payload.version, payload.model_dump())
    except (OSError, ModelValidationError) as exc:
        raise HTTPException(
            status_code=500,
            detail={"error": "artifact_write_failed", "message": str(exc)},
        ) from exc

    try:
        result = await service.swap_in_path(
            version=payload.version,
            source_path=str(target),
            expected_active=payload.expected_active_version,
            test_features=payload.test_features,
            slow_load_ms=payload.slow_load_ms,
            simulate_load_failure=payload.simulate_load_failure,
        )
    finally:
        # The worker process holds its own loaded copy in memory; the staging
        # file is only needed for the load.  Published artifacts live under
        # ``models/<version>.json`` and are never overwritten by an upload.
        with contextlib.suppress(FileNotFoundError):
            target.unlink()
    return result


@app.get("/admin/versions", tags=["admin"], summary="Version registry")
def versions() -> Dict[str, Any]:
    snapshot = service.registry.snapshot()
    return {
        "active_version": snapshot["active_version"],
        "capacity": snapshot["capacity"],
        "slots_in_use": snapshot["slots_in_use"],
        "versions": sorted(
            snapshot["versions"].values(), key=lambda v: v.get("created_at", 0)
        ),
    }


@app.get(
    "/admin/status",
    response_model=StatusView,
    tags=["admin"],
    summary="Active version, in-flight counts and process states",
)
def status() -> StatusView:
    return service.status()


@app.get(
    "/infer/{inference_id}/verify",
    response_model=VerifyResult,
    responses={
        200: {
            "description": (
                "Record exists and replay ran. Check ``status``: ``consistent`` or "
                "``prediction_mismatch``."
            )
        },
        404: {"model": VerifyNotFound, "description": "No record for that inference id"},
        409: {
            "model": VerifyNotFound,
            "description": (
                "Record exists but cannot be replayed: incomplete record or missing / "
                "altered / invalid archived weights"
            ),
        },
    },
    tags=["audit"],
    summary="Re-check a returned decision against the archived original weights",
)
def verify_inference(inference_id: str) -> JSONResponse:
    """Recompute a recorded decision with the archived original weights.

    This is read-only: it never spawns a model process and works after the
    serving version has been drained or the API restarted.  Every outcome is
    reported in ``status``:

    ``consistent``, ``prediction_mismatch``, ``record_missing``,
    ``record_incomplete``, ``artifact_missing``, ``artifact_digest_mismatch``,
    ``artifact_invalid``.
    """
    result = service.audit.verify(inference_id)
    body = result.as_dict()
    return JSONResponse(
        content=body,
        status_code=VERIFY_STATUS_CODES.get(result.status, 409),
    )


@app.get(
    "/admin/inferences",
    response_model=List[AuditRecordView],
    tags=["audit"],
    summary="Recent durable inference records (newest first)",
)
def list_inferences(limit: int = 50) -> List[AuditRecordView]:
    limit = max(1, min(int(limit), 500))
    return [AuditRecordView(**record) for record in service.audit.list_records(limit)]


@app.get(
    "/admin/inferences/{inference_id}",
    response_model=AuditRecordView,
    responses={
        404: {"description": "No durable record for that inference id"},
        409: {"description": "Record exists but is incomplete"},
    },
    tags=["audit"],
    summary="The durable record behind one returned decision",
)
def get_inference(inference_id: str) -> AuditRecordView:
    record, problem = service.audit.read_record(inference_id)
    if record is None:
        status_code = 404 if "no record" in problem or "not a valid id" in problem else 409
        raise HTTPException(
            status_code=status_code,
            detail={
                "error": (
                    STATUS_RECORD_MISSING
                    if status_code == 404
                    else STATUS_RECORD_INCOMPLETE
                ),
                "inference_id": inference_id,
                "message": problem,
            },
        )
    return AuditRecordView(**record)
