"""Durable inference-decision records and offline replay verification.

Every successful ``/infer`` returns an ``inference_id``.  Before the API
returns that success it durably writes one record::

    audit/records/<inference_id>.json
        inference_id, accepted_version, features, label, score,
        model_sha256, created_at, ...

``model_sha256`` is the SHA-256 of the *exact model file bytes* that the model
process loaded.  The worker reports that digest, and the API only accepts a
candidate for activation when it matches the bytes the API archived first.

The archived original weights live in a content-addressed store::

    audit/artifacts/<sha256>.json

so a decision can be replayed long after the serving version has been drained,
the API restarted, or the version id reused.  Verification distinguishes:

* ``record_missing``            -- no durable record for that inference id
* ``record_incomplete``         -- the record file is absent/corrupt/incomplete
* ``artifact_missing``          -- the archived weights for the record are gone
* ``artifact_digest_mismatch``  -- archived bytes no longer hash to the record
* ``artifact_invalid``          -- archived bytes hash correctly but do not parse
* ``prediction_mismatch``       -- replay disagrees with the recorded decision
* ``consistent``                -- record and replay agree
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.models import (
    ModelValidationError,
    load_model_bytes,
    sha256_bytes,
    validate_version_id,
)

RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

STATUS_RECORD_MISSING = "record_missing"
STATUS_RECORD_INCOMPLETE = "record_incomplete"
STATUS_ARTIFACT_MISSING = "artifact_missing"
STATUS_ARTIFACT_DIGEST_MISMATCH = "artifact_digest_mismatch"
STATUS_ARTIFACT_INVALID = "artifact_invalid"
STATUS_PREDICTION_MISMATCH = "prediction_mismatch"
STATUS_CONSISTENT = "consistent"

# Replayed and recorded scores are produced by the same NumPy expression on
# the same archived weights; a tiny tolerance only absorbs JSON round-trip
# representation differences, not a real disagreement.
SCORE_ABS_TOL = 1e-9
SCORE_REL_TOL = 1e-9

_REQUIRED = (
    "inference_id",
    "accepted_version",
    "features",
    "label",
    "score",
    "model_sha256",
    "created_at",
)


class AuditError(RuntimeError):
    """A durable record or artifact could not be written reliably."""


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        # Some filesystems do not support directory fsync; the file fsync
        # above still guarantees durable contents where it matters.
        pass
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` so that the final name only ever holds a whole file.

    The temporary file lives in the same directory, is fsynced, then renamed;
    the directory is fsynced as well.  A crash mid-write leaves only a dot
    temporary file, never a half-written ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _canonical_json(payload: Dict[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.match(value))


def validate_record(record: Any) -> Dict[str, Any]:
    """Return a normalised record or raise ``ValueError``.

    Completeness is checked structurally: every required field present with
    the right type.  Records are written atomically, so a parseable record
    that passes this check is a whole record.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    missing = [key for key in _REQUIRED if key not in record]
    if missing:
        raise ValueError(f"record is missing required field(s): {', '.join(missing)}")

    inference_id = record["inference_id"]
    if not isinstance(inference_id, str) or not RECORD_ID_RE.match(inference_id):
        raise ValueError("record inference_id is not a valid id")

    try:
        version = validate_version_id(record["accepted_version"])
    except ModelValidationError as exc:
        raise ValueError(f"record accepted_version is invalid: {exc}") from exc

    features = record["features"]
    if not isinstance(features, list) or not features:
        raise ValueError("record features must be a non-empty list")
    if not all(_is_finite_number(value) for value in features):
        raise ValueError("record features must all be finite numbers")

    label = record["label"]
    if not isinstance(label, str) or not label:
        raise ValueError("record label must be a non-empty string")

    if not _is_finite_number(record["score"]):
        raise ValueError("record score must be a finite number")

    if not _valid_sha256(record["model_sha256"]):
        raise ValueError("record model_sha256 must be a 64-char lowercase hex digest")

    if not _is_finite_number(record["created_at"]):
        raise ValueError("record created_at must be a finite number")

    return {
        "schema": 1,
        "inference_id": inference_id,
        "accepted_version": version,
        "features": [float(value) for value in features],
        "label": label,
        "score": float(record["score"]),
        "model_sha256": record["model_sha256"],
        "created_at": float(record["created_at"]),
        "elapsed_ms": (
            float(record["elapsed_ms"])
            if _is_finite_number(record.get("elapsed_ms"))
            else None
        ),
    }


def make_record(
    inference_id: str,
    accepted_version: str,
    features: List[float],
    label: str,
    score: float,
    model_sha256: str,
    elapsed_ms: Optional[float] = None,
) -> Dict[str, Any]:
    record = {
        "inference_id": inference_id,
        "accepted_version": accepted_version,
        "features": list(features),
        "label": label,
        "score": float(score),
        "model_sha256": model_sha256,
        "created_at": time.time(),
    }
    if elapsed_ms is not None:
        record["elapsed_ms"] = float(elapsed_ms)
    return validate_record(record)


@dataclass
class Verification:
    inference_id: str
    status: str
    ok: bool
    detail: str
    record: Optional[Dict[str, Any]] = None
    replay: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "inference_id": self.inference_id,
            "ok": self.ok,
            "status": self.status,
            "detail": self.detail,
            "record": self.record,
            "replay": self.replay,
            **self.extra,
        }


class AuditStore:
    """Content-addressed artifact archive plus one durable record per inference."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.records_dir = self.root / "records"
        self.artifacts_dir = self.root / "artifacts"

    def ensure_dirs(self) -> None:
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    # -- artifacts -------------------------------------------------------
    def artifact_path(self, digest: str) -> Path:
        return self.artifacts_dir / f"{digest}.json"

    def archive_artifact_bytes(self, data: bytes) -> str:
        """Durably archive the exact candidate bytes; return their SHA-256.

        Raises ``AuditError`` if the archive cannot be made reliable.  If the
        content-addressed file already exists it is re-verified: a pre-existing
        file whose bytes do not hash to its own name is an archive corruption,
        and activation must not proceed on top of it.
        """
        digest = sha256_bytes(data)
        path = self.artifact_path(digest)
        try:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                existing = path.read_bytes()
                if sha256_bytes(existing) == digest:
                    return digest
                raise AuditError(
                    f"archived artifact {digest} is corrupt: its bytes hash to "
                    f"{sha256_bytes(existing)}"
                )
            atomic_write(path, data)
            stored = path.read_bytes()
        except AuditError:
            raise
        except Exception as exc:
            raise AuditError(f"could not archive artifact {digest}: {exc}") from exc
        if sha256_bytes(stored) != digest:
            raise AuditError(f"archived artifact {digest} failed read-back verification")
        return digest

    # -- records ---------------------------------------------------------
    def record_path(self, inference_id: str) -> Path:
        return self.records_dir / f"{inference_id}.json"

    def write_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Durably persist a complete record before the API reports success."""
        normalised = validate_record(record)
        path = self.record_path(normalised["inference_id"])
        try:
            atomic_write(path, _canonical_json(normalised))
            stored = json.loads(path.read_bytes())
        except Exception as exc:
            raise AuditError(
                f"could not persist inference record "
                f"{normalised['inference_id']}: {exc}"
            ) from exc
        try:
            validate_record(stored)
        except ValueError as exc:
            raise AuditError(
                f"persisted inference record {normalised['inference_id']} "
                f"failed read-back verification: {exc}"
            ) from exc
        return normalised

    def read_record(
        self, inference_id: str
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        if not RECORD_ID_RE.match(inference_id or ""):
            return None, "inference_id is not a valid id"
        path = self.record_path(inference_id)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None, f"no record for inference {inference_id!r}"
        except NotADirectoryError:
            # The records location itself is not a directory, so the record
            # cannot exist -- this is "missing", not a corrupt record.
            return None, f"no record for inference {inference_id!r}"
        except OSError as exc:
            return None, f"record for {inference_id!r} is unreadable: {exc}"
        try:
            record = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"record for {inference_id!r} is not valid JSON: {exc}"
        try:
            record = validate_record(record)
        except ValueError as exc:
            return None, f"record for {inference_id!r} is incomplete: {exc}"
        if record["inference_id"] != inference_id:
            return None, (
                f"record file {inference_id!r} contains a record for "
                f"{record['inference_id']!r} instead"
            )
        return record, ""

    def list_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        items: List[Tuple[float, Dict[str, Any]]] = []
        try:
            paths = list(self.records_dir.glob("*.json"))
        except OSError:
            return []
        for path in paths:
            try:
                record = json.loads(path.read_bytes())
                record = validate_record(record)
                if f"{record['inference_id']}.json" != path.name:
                    continue
                items.append((float(record["created_at"]), record))
            except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
                continue
        items.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in items[:limit]]

    # -- verification ----------------------------------------------------
    def verify(self, inference_id: str) -> Verification:
        """Replay a recorded decision with the archived original weights."""
        record, problem = self.read_record(inference_id)
        if record is None:
            status = (
                STATUS_RECORD_MISSING
                if "no record" in problem or "not a valid id" in problem
                else STATUS_RECORD_INCOMPLETE
            )
            return Verification(
                inference_id=inference_id,
                status=status,
                ok=False,
                detail=problem,
            )

        digest = record["model_sha256"]
        artifact_path = self.artifact_path(digest)
        try:
            data = artifact_path.read_bytes()
        except FileNotFoundError:
            return Verification(
                inference_id=inference_id,
                status=STATUS_ARTIFACT_MISSING,
                ok=False,
                detail=(
                    f"archived weights {digest} for the accepted version "
                    f"{record['accepted_version']!r} are missing"
                ),
                record=record,
                extra={"artifact_sha256": digest},
            )
        except OSError as exc:
            return Verification(
                inference_id=inference_id,
                status=STATUS_ARTIFACT_MISSING,
                ok=False,
                detail=f"archived weights {digest} are unreadable: {exc}",
                record=record,
                extra={"artifact_sha256": digest},
            )

        actual = sha256_bytes(data)
        if actual != digest:
            return Verification(
                inference_id=inference_id,
                status=STATUS_ARTIFACT_DIGEST_MISMATCH,
                ok=False,
                detail=(
                    f"archived file named {digest} actually hashes to {actual}; "
                    "the original weights were altered"
                ),
                record=record,
                extra={"artifact_sha256": digest, "actual_sha256": actual},
            )

        try:
            model, loaded_digest = load_model_bytes(
                data, version=record["accepted_version"]
            )
        except ModelValidationError as exc:
            return Verification(
                inference_id=inference_id,
                status=STATUS_ARTIFACT_INVALID,
                ok=False,
                detail=f"archived weights {digest} do not parse: {exc}",
                record=record,
                extra={"artifact_sha256": digest},
            )
        if loaded_digest != digest:  # pragma: no cover - defensive
            return Verification(
                inference_id=inference_id,
                status=STATUS_ARTIFACT_DIGEST_MISMATCH,
                ok=False,
                detail="parsed artifact digest disagrees with the record",
                record=record,
                extra={"artifact_sha256": digest, "actual_sha256": loaded_digest},
            )

        features = record["features"]
        replay_label: Optional[str] = None
        replay_score: Optional[float] = None
        if len(features) != model.n_features:
            mismatch = (
                f"record has {len(features)} features but archived model "
                f"{record['accepted_version']!r} expects {model.n_features}"
            )
        else:
            label, score = model.predict(_as_array(features))
            replay_label, replay_score = label, float(score)
            if label != record["label"]:
                mismatch = (
                    f"recorded label {record['label']!r} but replay predicts {label!r}"
                )
            elif not math.isclose(
                float(score),
                float(record["score"]),
                rel_tol=SCORE_REL_TOL,
                abs_tol=SCORE_ABS_TOL,
            ):
                mismatch = (
                    f"recorded score {record['score']!r} but replay scores {float(score)!r}"
                )
            else:
                mismatch = ""

        replay_payload = {
            "accepted_version": record["accepted_version"],
            "model_sha256": digest,
            "features": features,
            "label": replay_label,
            "score": replay_score,
            "recorded_label": record["label"],
            "recorded_score": record["score"],
            "n_features": model.n_features,
            "n_classes": model.n_classes,
        }
        if mismatch:
            return Verification(
                inference_id=inference_id,
                status=STATUS_PREDICTION_MISMATCH,
                ok=False,
                detail=mismatch,
                record=record,
                replay=replay_payload,
                extra={"artifact_sha256": digest},
            )
        return Verification(
            inference_id=inference_id,
            status=STATUS_CONSISTENT,
            ok=True,
            detail="replay with the archived original weights matches the record",
            record=record,
            replay=replay_payload,
            extra={"artifact_sha256": digest},
        )


def _as_array(features: List[float]):  # local import keeps numpy optional at import time
    import numpy as np

    return np.asarray(features, dtype=np.float64)
