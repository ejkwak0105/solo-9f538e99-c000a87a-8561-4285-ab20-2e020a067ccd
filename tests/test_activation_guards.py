"""End-to-end tests for activation guards and durable-record requirements.

These start a real API process.  The scenario tests drive failures through the
upload endpoint's demo hooks; the audit-write failure test suspends the API
process with SIGSTOP, makes the audit directory unusable, then resumes it, so
the in-flight inference in the model process is deterministic rather than a
timing race.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Api:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.port = _free_port()
        self.proc: subprocess.Popen | None = None
        self.log = open(data_dir / "api.log", "w", encoding="utf-8")

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _start(self) -> None:
        env = {**os.environ, "DATA_DIR": str(self.data_dir), "LOG_LEVEL": "WARNING"}
        self.proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "app.main:app",
                "--host", "127.0.0.1", "--port", str(self.port),
                "--log-level", "warning",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 30
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("API exited during startup")
            try:
                if httpx.get(f"{self.base}/healthz", timeout=1.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        raise TimeoutError("API did not start")

    def __enter__(self) -> "Api":
        self._start()
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is not None and self.proc.poll() is None:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGCONT)
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                self.proc.wait(10)
        subprocess.run(
            ["pkill", "-f", f"{self.data_dir}/workers"],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.log.close()


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    with Api(tmp_path_factory.mktemp("guards")) as server:
        yield server


W = [[1.0, 0.0], [0.0, 1.0]]
LABELS = ["a", "b"]


def upload(api: Api, version: str, **extra):
    return httpx.post(
        f"{api.base}/admin/models",
        json={"version": version, "weights": W, "bias": [0.0, 0.0], "labels": LABELS, **extra},
        timeout=40.0,
    )


def infer(api: Api, features=(0.9, 0.1), **extra):
    return httpx.post(f"{api.base}/infer", json={"features": list(features), **extra}, timeout=40.0)


def status(api: Api):
    return httpx.get(f"{api.base}/admin/status", timeout=5.0).json()


def test_load_failure_does_not_activate_and_keeps_old(api):
    assert upload(api, "base").status_code == 201
    before = status(api)
    digest_before = before["active_version"]

    failed = upload(api, "candidate", simulate_load_failure=True)
    assert failed.status_code == 502, failed.text
    assert failed.json()["detail"]["fallback_version"] == digest_before
    after = status(api)
    assert after["active_version"] == digest_before
    candidate = next(v for v in after["versions"] if v["version"] == "candidate")
    assert candidate["state"] == "failed"
    # The old version still answers, and its successes are recorded.
    result = infer(api).json()
    assert result["version"] == digest_before
    assert httpx.get(
        f"{api.base}/infer/{result['inference_id']}/verify", timeout=5.0
    ).json()["status"] == "consistent"


def test_audit_write_failure_is_not_reported_as_success(api):
    """A success must not be returned unless the record is durably stored."""
    import threading

    assert status(api)["active_version"] is not None
    records_dir = api.data_dir / "audit" / "records"
    bad = api.data_dir / "audit" / "records_hidden"
    assert records_dir.is_dir()

    # Freeze the API on a slow inference that has been admitted but not yet
    # completed, so the worker is certainly holding it.
    started = threading.Event()
    outcome: dict = {}

    def call():
        try:
            outcome["resp"] = infer(api, slow_ms=1500, timeout=30)
        except Exception as exc:  # pragma: no cover - connection errors
            outcome["error"] = exc
        finally:
            started.set()

    t = threading.Thread(target=call)
    t.start()
    # Wait until the request is visible as in-flight, then freeze the API.
    deadline = time.time() + 10
    while time.time() < deadline and status(api)["total_in_flight"] < 1:
        time.sleep(0.02)
    assert status(api)["total_in_flight"] >= 1
    os.kill(api.proc.pid, signal.SIGSTOP)
    time.sleep(0.2)
    records_dir.rename(bad)
    records_dir.write_bytes(b"not a directory")  # record write must now fail
    os.kill(api.proc.pid, signal.SIGCONT)
    t.join(30)

    assert "resp" in outcome
    resp = outcome["resp"]
    assert resp.status_code == 500, resp.text
    detail = resp.json()["detail"]
    assert detail["error"] == "audit_write_failed"
    # No half-written record is left behind and it is not queryable.
    inference_id = detail["inference_id"]
    assert not (bad / f"{inference_id}.json").exists()
    verify = httpx.get(f"{api.base}/infer/{inference_id}/verify", timeout=5.0)
    assert verify.json()["status"] == "record_missing"

    # The worker slot has already been released and serving continues.
    time.sleep(0.5)
    assert status(api)["total_in_flight"] == 0

    # Restore the directory: subsequent successes record normally.
    records_dir.unlink()
    bad.rename(records_dir)
    ok = infer(api)
    assert ok.status_code == 200, ok.text
    assert httpx.get(
        f"{api.base}/infer/{ok.json()['inference_id']}/verify", timeout=5.0
    ).json()["status"] == "consistent"


def test_unarchivable_candidate_is_not_activated(api):
    """Weights that cannot be durably archived must never become active."""
    assert status(api)["active_version"] is not None
    before = status(api)["active_version"]
    artifacts_dir = api.data_dir / "audit" / "artifacts"
    hidden = api.data_dir / "audit" / "artifacts_hidden"
    artifacts_dir.rename(hidden)
    artifacts_dir.write_bytes(b"not a directory")  # archiving must fail
    try:
        resp = upload(api, f"unarchived-{uuid.uuid4().hex[:6]}")
        assert resp.status_code == 500, resp.text
        detail = resp.json()["detail"]
        assert detail["error"] == "artifact_archive_failed"
        assert detail["active_version"] == before
        assert status(api)["active_version"] == before
        assert infer(api).status_code == 200
    finally:
        artifacts_dir.unlink()
        hidden.rename(artifacts_dir)
