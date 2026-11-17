"""Integration tests against a real API process and real worker processes.

These exercise the guarantees that only show up with real OS processes:
version pinning, serving during candidate load, load-failure fallback, the
two-process cap, and the fact that a client timeout does *not* free the slot
until the worker has actually finished.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ApiServer:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.port = _free_port()
        self.proc: subprocess.Popen | None = None
        self.log = open(data_dir / "api.log", "w", encoding="utf-8")

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "ApiServer":
        env = {**os.environ, "DATA_DIR": str(self.data_dir), "LOG_LEVEL": "WARNING"}
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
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
                raise RuntimeError("API exited during startup:\n" + self._tail())
            try:
                if httpx.get(f"{self.base}/healthz", timeout=1.0).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        raise TimeoutError("API did not start:\n" + self._tail())

    def __exit__(self, *exc) -> None:
        self.stop()
        self.log.close()

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            os.killpg(os.getpgid(self.proc.pid), 15)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self.proc.pid), 9)
                self.proc.wait(10)
        self.proc = None
        # Any model workers belong to their own process groups; the API stops
        # them on shutdown, but reap stragglers that could poison later tests.
        subprocess.run(
            ["pkill", "-f", f"{self.data_dir}/workers"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def restart(self) -> None:
        """Stop the API and start a fresh process against the same data dir."""
        self.stop()
        self.__enter__()

    def _tail(self) -> str:
        self.log.flush()
        return self.log.name


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("qcdata")
    with ApiServer(data_dir) as server:
        yield server
    shutil.rmtree(data_dir, ignore_errors=True)


def artifact(version: str, weights, bias, labels, **extra):
    return {"version": version, "weights": weights, "bias": bias, "labels": labels, **extra}


W_A = [[1.0, 0.0], [0.0, 1.0]]
W_B = [[0.0, 1.0], [1.0, 0.0]]
LABELS = ["defect-A", "defect-B"]


def upload(api: ApiServer, payload, timeout=40.0):
    return httpx.post(f"{api.base}/admin/models", json=payload, timeout=timeout)


def infer(api: ApiServer, features, timeout_ms=None, slow_ms=0, timeout=40.0):
    body = {"features": features, "slow_ms": slow_ms}
    if timeout_ms is not None:
        body["timeout_ms"] = timeout_ms
    return httpx.post(f"{api.base}/infer", json=body, timeout=timeout)


def status(api: ApiServer):
    return httpx.get(f"{api.base}/admin/status", timeout=5.0).json()


def wait_for(predicate, timeout=10.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met in time")


def slot_states(api: ApiServer):
    return [(s["slot_id"], s["version"], s["process_state"]) for s in status(api)["slots"]]


def test_01_initial_load_and_inference(api):
    resp = upload(api, artifact("v1", W_A, [0.0, 0.0], LABELS))
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["previous_version"] is None
    assert body["state"] == "active"

    result = infer(api, [0.9, 0.1])
    assert result.status_code == 200, result.text
    payload = result.json()
    assert payload["version"] == "v1"
    assert payload["label"] == "defect-A"
    assert payload["score"] == pytest.approx(0.9)

    st = status(api)
    assert st["active_version"] == "v1"
    assert st["slots_in_use"] == 1
    assert st["total_in_flight"] == 0
    assert st["total_completed"] >= 1


def test_02_feature_width_mismatch(api):
    resp = infer(api, [1.0, 2.0, 3.0])
    assert resp.status_code == 422
    assert resp.json()["detail"]["error"] == "feature_dimension_mismatch"
    assert status(api)["total_in_flight"] == 0


def test_03_load_failure_keeps_old_version(api):
    before = status(api)["slots_in_use"]
    resp = upload(
        api,
        artifact("bad-load", W_B, [0.0, 0.0], LABELS, simulate_load_failure=True),
    )
    assert resp.status_code == 502, resp.text
    detail = resp.json()["detail"]
    assert detail["error"] == "candidate_load_failed"
    assert detail["fallback_version"] == "v1"

    st = status(api)
    assert st["active_version"] == "v1"
    assert st["slots_in_use"] == before  # candidate slot released
    failed = next(v for v in st["versions"] if v["version"] == "bad-load")
    assert failed["state"] == "failed"
    assert "simulated" in failed["error"]
    # Old version still answers with the old weights.
    assert infer(api, [0.9, 0.1]).json()["label"] == "defect-A"


def test_04_invalid_artifact_rejected(api):
    resp = upload(api, artifact("broken", [[1.0, 2.0]], [0.0, 0.0], ["a"]))
    assert resp.status_code == 422
    assert resp.json()["detail"]["error"] == "invalid_artifact"


def test_05_old_version_serves_during_candidate_load(api):
    observations = []
    resp = {}

    def do_upload():
        resp["r"] = upload(
            api, artifact("v2", W_B, [0.0, 0.0], LABELS, slow_load_ms=1200)
        )

    import threading

    t = threading.Thread(target=do_upload)
    t.start()
    deadline = time.time() + 1.0
    while time.time() < deadline:
        r = infer(api, [0.9, 0.1])
        if r.status_code == 200:
            observations.append(r.json()["version"])
        time.sleep(0.1)
    t.join()
    assert resp["r"].status_code == 201, resp["r"].text
    assert observations, "old version did not answer during candidate load"
    assert set(observations) <= {"v1", "v2"}
    assert "v1" in observations

    st = status(api)
    assert st["active_version"] == "v2"
    v1 = next(v for v in st["versions"] if v["version"] == "v1")
    assert v1["state"] == "retired"


def test_06_timeout_does_not_release_slot(api):
    # Let the drain of v1 settle first so both slots are known.
    wait_for(lambda: status(api)["slots_in_use"] == 1)

    # Long enough that the upload's bounded drain-wait (3s) expires.
    resp = infer(api, [0.9, 0.1], timeout_ms=150, slow_ms=6000)
    assert resp.status_code == 504, resp.text
    detail = resp.json()["detail"]
    assert detail["error"] == "inference_timeout"
    assert detail["version"] == "v2"

    # Immediately after the client gave up the work is still running.
    st = status(api)
    assert st["total_in_flight"] == 1
    assert st["active_version"] == "v2"

    # Swap commits while the old request is still computing.
    resp2 = upload(api, artifact("v3", W_A, [0.0, 0.0], LABELS))
    assert resp2.status_code == 201, resp2.text
    st = status(api)
    assert st["active_version"] == "v3"
    states = dict((s["version"], s["process_state"]) for s in st["slots"] if s["version"])
    assert states.get("v2") == "draining"
    assert st["slots_in_use"] == 2

    # Third load must be refused while the drain is still held by real work.
    resp3 = upload(api, artifact("v4", W_B, [0.0, 0.0], LABELS))
    assert resp3.status_code == 429, resp3.text
    assert resp3.json()["detail"]["error"] == "capacity_exhausted"
    assert status(api)["active_version"] == "v3"  # never stopped the current version

    # New traffic already goes to the new version.
    assert infer(api, [0.9, 0.1]).json()["version"] == "v3"

    # Once the slow work actually finishes, the drained slot is released.
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=15)
    st = status(api)
    v2 = next(v for v in st["versions"] if v["version"] == "v2")
    assert v2["state"] == "retired"
    assert v2["process_state"] == "idle"
    assert st["total_in_flight"] == 0


def test_07_third_version_loads_after_release(api):
    resp = upload(api, artifact("v4", W_B, [0.0, 0.0], LABELS))
    assert resp.status_code == 201, resp.text
    st = status(api)
    assert st["active_version"] == "v4"
    in_use = [s for s in st["slots"] if s["process_state"] != "idle"]
    assert len(in_use) == 2  # v4 active + v3 draining
    assert infer(api, [0.9, 0.1]).json()["version"] == "v4"


def test_08_concurrent_swaps_one_winner(api):
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)
    import threading

    results = []

    def go(version, weights, slow):
        results.append(
            (
                version,
                upload(
                    api,
                    artifact(version, weights, [0.0, 0.0], LABELS, slow_load_ms=slow),
                ).status_code,
            )
        )

    t1 = threading.Thread(target=go, args=("c1", W_A, 1200))
    t2 = threading.Thread(target=go, args=("c2", W_B, 0))
    t1.start()
    time.sleep(0.25)
    t2.start()
    t1.join()
    t2.join()
    winners = [v for v, code in results if code == 201]
    losers = [v for v, code in results if code == 409]
    assert len(winners) == 1, results
    assert len(losers) == 1, results
    assert status(api)["active_version"] == winners[0]


def test_08b_duplicate_id_concurrent_uploads(api):
    """Two simultaneous uploads of the same id: exactly one wins, one 409."""
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)
    import threading

    codes = []

    def go():
        codes.append(upload(api, artifact("dup", W_A, [0.0, 0.0], LABELS)).status_code)

    threads = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(codes) == [201, 409], codes
    assert status(api)["active_version"] == "dup"
    # The loser must not leave a stale swap claim behind: another swap works.
    resp = upload(api, artifact("dup-next", W_B, [0.0, 0.0], LABELS))
    assert resp.status_code == 201, resp.text


def test_09_status_reports_processes_and_counts(api):
    st = status(api)
    assert st["capacity"] == 2
    assert 1 <= st["slots_in_use"] <= 2
    for slot in st["slots"]:
        assert slot["process_state"] in {"loading", "active", "draining", "idle"}
        if slot["version"] is not None:
            assert slot["alive"] is True
            assert slot["pid"] is not None
    active_slots = [s for s in st["slots"] if s["process_state"] == "active"]
    assert len(active_slots) == 1
    assert active_slots[0]["version"] == st["active_version"]


def test_10_duplicate_version_is_conflict(api):
    active = status(api)["active_version"]
    resp = upload(api, artifact(active, W_A, [0.0, 0.0], LABELS))
    assert resp.status_code == 409
    assert resp.json()["detail"]["error"] == "version_exists"


def test_11_stale_expected_version(api):
    resp = upload(
        api,
        artifact(
            f"stale-{uuid.uuid4().hex[:6]}",
            W_A,
            [0.0, 0.0],
            LABELS,
            expected_active_version="does-not-exist",
        ),
    )
    assert resp.status_code == 409
    assert resp.json()["detail"]["error"] == "swap_conflict"


def test_12_no_model_after_shutdown(api):
    # Sanity: the service still answers health and exposes /docs.
    assert httpx.get(f"{api.base}/healthz", timeout=5).status_code == 200
    assert httpx.get(f"{api.base}/docs", timeout=5).status_code == 200
    assert httpx.get(f"{api.base}/openapi.json", timeout=5).status_code == 200


# ---------------------------------------------------------------------------
# Decision traceability: durable records + replay verification
# ---------------------------------------------------------------------------


def verify(api: ApiServer, inference_id: str):
    return httpx.get(f"{api.base}/infer/{inference_id}/verify", timeout=10.0)


def audit_records(api: ApiServer):
    return httpx.get(f"{api.base}/admin/inferences", timeout=5.0).json()


def test_13_success_records_complete_decision(api):
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)
    resp = infer(api, [0.9, 0.1])
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["inference_id"]) == 32
    assert len(body["model_sha256"]) == 64

    record = httpx.get(
        f"{api.base}/admin/inferences/{body['inference_id']}", timeout=5.0
    )
    assert record.status_code == 200, record.text
    doc = record.json()
    assert doc["inference_id"] == body["inference_id"]
    assert doc["accepted_version"] == body["version"]
    assert doc["features"] == [0.9, 0.1]
    assert doc["label"] == body["label"]
    assert doc["score"] == pytest.approx(body["score"])
    assert doc["model_sha256"] == body["model_sha256"]

    uploaded = httpx.get(f"{api.base}/admin/versions", timeout=5.0).json()
    active = next(v for v in uploaded["versions"] if v["version"] == body["version"])
    # The record digest is the digest of the archived artifact for that version.
    assert active["artifact_sha256"] == body["model_sha256"]
    archived = Path(active["artifact_path"])
    assert archived.is_file()

    listed = audit_records(api)
    assert any(item["inference_id"] == body["inference_id"] for item in listed)


def test_14_verify_replays_after_version_retired(api):
    # Capture a decision on the current version, then replace it so the
    # serving process has been drained before the re-check happens.
    resp = infer(api, [0.9, 0.1])
    assert resp.status_code == 200, resp.text
    old = resp.json()
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)

    swap = upload(api, artifact(f"after-{uuid.uuid4().hex[:8]}", W_B, [0.0, 0.0], LABELS))
    assert swap.status_code == 201, swap.text
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=15)
    st = status(api)
    retired = next(v for v in st["versions"] if v["version"] == old["version"])
    assert retired["state"] == "retired"
    assert retired["process_state"] == "idle"

    result = verify(api, old["inference_id"])
    assert result.status_code == 200, result.text
    payload = result.json()
    assert payload["status"] == "consistent"
    assert payload["ok"] is True
    assert payload["replay"]["label"] == old["label"]
    assert payload["replay"]["score"] == pytest.approx(old["score"])
    assert payload["replay"]["model_sha256"] == old["model_sha256"]


def test_15_verify_distinguishes_failures(api):
    # Missing record.
    missing = verify(api, "does-not-exist-" + uuid.uuid4().hex[:8])
    assert missing.status_code == 404
    assert missing.json()["status"] == "record_missing"

    resp = infer(api, [0.9, 0.1])
    assert resp.status_code == 200, resp.text
    iid = resp.json()["inference_id"]
    recorded = httpx.get(f"{api.base}/admin/inferences/{iid}", timeout=5.0).json()
    digest = recorded["model_sha256"]
    artifact = api.data_dir / "audit" / "artifacts" / f"{digest}.json"
    record = api.data_dir / "audit" / "records" / f"{iid}.json"
    original_artifact = artifact.read_bytes()
    original_record = record.read_bytes()

    # Altered archived weights: digest mismatch, not a prediction verdict.
    artifact.write_bytes(original_artifact.replace(b"1.0", b"7.0"))
    altered = verify(api, iid)
    assert altered.status_code == 409
    assert altered.json()["status"] == "artifact_digest_mismatch"

    # Missing archived weights.
    artifact.unlink()
    gone = verify(api, iid)
    assert gone.status_code == 409
    assert gone.json()["status"] == "artifact_missing"

    # Incomplete record.
    record.write_bytes(b'{"inference_id": "' + iid.encode() + b'"')
    incomplete = verify(api, iid)
    assert incomplete.status_code == 409
    assert incomplete.json()["status"] == "record_incomplete"

    # Record present but disagrees with the replay.
    doc = json.loads(original_record)
    doc["label"] = "definitely-not-the-label"
    record.write_bytes(json.dumps(doc).encode())
    artifact.write_bytes(original_artifact)
    mismatch = verify(api, iid)
    assert mismatch.status_code == 200
    payload = mismatch.json()
    assert payload["status"] == "prediction_mismatch"
    assert payload["ok"] is False
    assert payload["replay"]["label"] == recorded["label"]

    # Restoring both returns to a consistent verdict.
    record.write_bytes(original_record)
    restored = verify(api, iid)
    assert restored.status_code == 200
    assert restored.json()["status"] == "consistent"


def test_16_timed_out_inference_is_not_recorded(api):
    resp = infer(api, [0.9, 0.1], timeout_ms=100, slow_ms=2000)
    assert resp.status_code == 504, resp.text
    detail = resp.json()["detail"]
    # The API reports the id it would have used, but no success was returned.
    assert verify(api, detail["inference_id"]).json()["status"] == "record_missing"
    wait_for(lambda: status(api)["total_in_flight"] == 0, timeout=15)


def test_17_records_survive_api_restart(api):
    """Records and archives survive an API restart; old versions stay checkable."""
    resp = infer(api, [0.9, 0.1])
    assert resp.status_code == 200, resp.text
    body = resp.json()

    api.restart()
    assert verify(api, body["inference_id"]).json()["status"] == "consistent"
    # Nothing is active after a bare restart, so no new record can appear.
    assert infer(api, [0.9, 0.1]).status_code == 503
    assert httpx.get(f"{api.base}/admin/inferences", timeout=5.0).status_code == 200
