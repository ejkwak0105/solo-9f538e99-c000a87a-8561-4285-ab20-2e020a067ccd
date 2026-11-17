# Edge QC Classifier Inference Service

A FastAPI + NumPy inference service for an edge quality-control machine with a
hard constraint: **the machine can host at most two model processes**. Models
are replaced online — without dropping accepted inference and without ever
running a third model process.

```
POST /infer                    classify a feature vector (with optional client timeout)
POST /admin/models             upload weights/bias/labels and hot-swap the model in
GET  /admin/versions           version registry
GET  /admin/status             active version, in-flight counts, per-process state
GET  /infer/{id}/verify        re-check a returned decision against archived weights
GET  /admin/inferences         recent durable decision records
GET  /admin/inferences/{id}    one durable decision record
GET  /healthz                  liveness
GET  /docs                     Swagger UI (interactive; shows every field)
```

## Running it

```bash
docker compose up --build
# API + Swagger UI:  http://localhost:8000/docs
# quick demo:        python examples/demo.py http://localhost:8000
```

Or without Docker:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
DATA_DIR=./data uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Tests (they start real API and model processes):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Model artifact

Each version is a linear classifier. 120 draws a class per row: `score =
weights @ features + bias`, and the highest-scoring label wins.

```json
{
  "version": "v2",
  "weights": [[1.2, -0.4, 0.0, 0.3],
              [-0.2, 0.9, 0.5, -0.1],
              [0.1, -0.8, 1.1, 0.2]],
  "bias": [-0.10, 0.05, -0.20],
  "labels": ["pass", "scratch", "dent"]
}
```

`weights` must be `n_classes x n_features`, `bias` must have `n_classes`
entries, and `labels` must be `n_classes` unique non-empty strings. Anything
else is rejected with 422 before a process is started.

`POST /admin/models` also accepts these optional fields:

| field | purpose |
| --- | --- |
| `test_features` | vector for the pre-activation smoke test (defaults to zeros) |
| `expected_active_version` | optimistic guard; 409 if the active version changed |
| `slow_load_ms` | demo: delay worker readiness to watch the old version serve |
| `simulate_load_failure` | demo: make the new worker report a load failure |

## Decision traceability (inference records and re-checks)

A QC auditor has to re-check a classification **after** the model was swapped
or the API was restarted. Every successful `/infer` therefore returns:

| field | meaning |
| --- | --- |
| `inference_id` | stable id for this decision, used by the verify endpoint |
| `version` | accepted version (pinned at admission) |
| `features`, `label`, `score` | the decision itself |
| `model_sha256` | SHA-256 of the **exact model file bytes** the worker loaded |
| `elapsed_ms` | wall time of the call |

The API and the model process agree on that digest through a handshake:

1. Before a candidate process is started, the API fsyncs the uploaded bytes to
   a content-addressed archive `DATA_DIR/audit/artifacts/<sha256>.json` and
   binds that digest to the candidate in the registry. If archiving fails the
   upload fails and the current version keeps serving — **weights that are not
   reliably archived are never activated**.
2. The worker hashes the same byte string it parses (`load_model_with_digest`),
   reports the digest in its ready handshake and in every `/infer` response.
   A mismatch (or a missing digest) fails the candidate with 502 and frees its
   slot; the old version keeps serving. Every inference response is also
   re-checked against the digest pinned when the request was admitted.
3. Before `/infer` returns 200, one record is written durably to
   `DATA_DIR/audit/records/<inference_id>.json` (temp file + fsync + atomic
   rename + directory fsync) and read back/validated. If that fails the request
   returns **500 `audit_write_failed`**, never a success, and leaves **no**
   half-written record. A 504 (client timeout) has no result, so it records
   nothing; the `inference_id` in its detail verifies as `record_missing`.

`GET /infer/{inference_id}/verify` re-runs the classifier offline with the
archived original weights (no model process is spawned) and reports:

| `status` | HTTP | meaning |
| --- | --- | --- |
| `consistent` | 200 | replay label and score match the record and the digest verifies |
| `prediction_mismatch` | 200 | record exists but replay disagrees (label, score or feature width) |
| `record_missing` | 404 | no durable record for that id |
| `record_incomplete` | 409 | record file is truncated/corrupt or a required field is missing |
| `artifact_missing` | 409 | archived original weights for the record are gone |
| `artifact_digest_mismatch` | 409 | archived bytes no longer hash to the recorded `model_sha256` |
| `artifact_invalid` | 409 | archived bytes hash correctly but do not parse as an artifact |

The body always carries `ok`, `status`, `detail`, the original `record`, and
(for replayable cases) a `replay` block with the recomputed label/score and the
digest. Because the archive is content-addressed and independent of the
registry, verification works after the serving version has been drained and
after an API restart. Records can be listed with `GET /admin/inferences` and
fetched with `GET /admin/inferences/{id}`.

## The guarantees and how they are enforced

Each version runs in **its own OS process** (`python -m app.worker_launcher`,
its own process group, private loopback HTTP port). The API process is the only
owner of lifecycle decisions and keeps the registry in a
`multiprocessing.Manager`, so HTTP concurrency cannot race the accounting.
Two fixed slots, `slot-0` and `slot-1`, are the two-process budget.

```
(vacant) --reserve--> loading --commit--> active --retire--> draining --exit--> idle
                           └── load/test failed ──────────────> failed (slot freed)
```

* **At most two model processes.** A slot is reserved only when it is `idle`.
  It becomes `idle` only after the worker's OS process has exited *and* the
  slot's in-flight counter is zero. A `loading` candidate and the `active`
  version both occupy slots, so a third load gets 429 while a swap is in
  progress. The API refuses to start twice against the same data directory
  (file lock), so there is only ever one budget owner.
* **The old version serves during load.** Promotion is one atomic registry
  operation (`commit_swap`) performed only after the candidate answers a
  smoke-test inference. Until then traffic goes to the old process. A failed
  load or smoke test stops the candidate, frees its slot, and returns 502 with
  `fallback_version` = the still-active old version.
* **Accepted inference is pinned to its version.** `accept_work` reads the
  active version *and* increments that slot's in-flight counter in one lock.
  The returned version is used for the whole request. A swap commits
  afterwards, the request still executes on the process it was accepted for.
* **Timeouts do not end the work.** `timeout_ms` (or its seconds alias
  `timeout_seconds`, or the API's default) bounds only how long the caller
  waits. On expiry the client gets 504, but the worker call runs in a task
  shielded from the request timeout/cancellation, and the in-flight counter is
  decremented when the worker actually returns. A disconnected client behaves
  the same way.
* **The old process exits only after real work ends.** The drain loop stops and
  reaps a `draining` process only when its in-flight count is zero. Just after
  a 504 you will see the old version `draining` with `in_flight: 1`; the slot
  is not reusable yet.
* **A full machine refuses the third version, without touching the current
  one.** While both slots are occupied, uploads get 429 (after a short bounded
  wait for a drain that is already finishing). The active version is never
  stopped to make room.
* **Concurrent replacement of the same old version: at most one wins.** A swap
  claims its old version in the registry before starting a process. A second
  swap from the same old version gets 409 immediately and never spawns a
  process. A stale `expected_active_version` also yields 409.
* **Crashed workers are reclaimed.** If a worker dies unexpectedly, its slot
  is released and, if it was active, the service reports 503 (no active model)
  rather than routing to a dead process.

## Demo scenarios

1. **Normal swap.** Upload `examples/models/v1.json`, infer, upload `v2`,
   infer. `/admin/status` shows the previous version `draining` then `idle`.
2. **Load failure.** Upload with `"simulate_load_failure": true` (or send an
   inconsistent artifact). You get 502/422; the old version keeps answering,
   and the candidate's slot is immediately free again.
3. **Slow inference + timeout + capacity.** `POST /infer` with
   `{"features": [...], "slow_ms": 6000, "timeout_ms": 150}`. You get 504.
   `/admin/status` still shows `in_flight: 1`. Upload a new version — it
   becomes active and the slow version goes `draining`. A third upload returns
   429 while the slow computation still runs. After it finishes the slot is
   released and the upload succeeds.
4. **Re-check a returned decision.** Run `/infer`, keep `inference_id`, swap
   versions (optionally twice, so the serving process is drained), then
   `GET /infer/<inference_id>/verify` → `consistent` with the archived original
   weights. Delete a record file under `DATA_DIR/audit/records` → `404
   record_missing`; delete an archived artifact under
   `DATA_DIR/audit/artifacts` → `409 artifact_missing`; alter its bytes →
   `409 artifact_digest_mismatch`; edit the recorded label → `200
   prediction_mismatch`.

`python examples/demo.py <base-url>` runs all four end to end.

## Observations from the smoke runs

- Single request latency on loopback: ~5–7 ms end to end (worker computation
  itself is microseconds; this includes HTTP round trips).
- After a 504, the drain gate held the slot for the full remaining computation
  (verified: 429 until the slow request finished, then `idle`).
- SIGTERM with an in-flight request: the request completed with 200, the API
  exited 0/-15 cleanly, and no worker processes remained.

## Layout

```
app/
  main.py             API, swap orchestration, drain loop, status, records
  process_manager.py  shared registry/state machine + worker process handles
  worker.py           per-version HTTP server (one process per version)
  worker_launcher.py  process entry point: load artifact, report digest, serve
  models.py           artifact validation, NumPy scoring, digest loading
  audit.py            durable inference records + offline replay verification
tests/
  test_models.py          artifact validation + scoring
  test_registry.py        state machine, claims, drain gate, crash reclaim, digests
  test_audit.py           record durability, archive integrity, every verify status
  test_api_integration.py real API + real worker processes (incl. restart re-check)
  test_activation_guards.py load-failure fallback and audit-write failure
examples/
  demo.py, models/*.json
```

## Configuration

| env var | default | meaning |
| --- | --- | --- |
| `DATA_DIR` | `/data` | models, staging, worker control dirs, instance lock |
| `AUDIT_DIR` | `$DATA_DIR/audit` | durable decision records and content-addressed artifact archive |
| `DEFAULT_INFER_TIMEOUT_MS` | `5000` | client wait when `timeout_ms` is omitted |
| `SWAP_WAIT_SECONDS` | `3` | how long an upload waits for a draining slot before 429 |
| `SHUTDOWN_GRACE_SECONDS` | `20` | how long shutdown waits for in-flight work |
| `BOOTSTRAP_VERSION` / `BOOTSTRAP_MODEL` | unset | optionally load one artifact at startup |
| `LOG_LEVEL` | `INFO` | logging |
