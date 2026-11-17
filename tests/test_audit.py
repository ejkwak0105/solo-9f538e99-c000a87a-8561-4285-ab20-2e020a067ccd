"""Unit tests for the durable audit store and offline replay verification."""

from __future__ import annotations

import json

import pytest

from app.audit import (
    SCORE_ABS_TOL,
    STATUS_ARTIFACT_DIGEST_MISMATCH,
    STATUS_ARTIFACT_INVALID,
    STATUS_ARTIFACT_MISSING,
    STATUS_CONSISTENT,
    STATUS_PREDICTION_MISMATCH,
    STATUS_RECORD_INCOMPLETE,
    STATUS_RECORD_MISSING,
    AuditError,
    AuditStore,
    atomic_write,
    make_record,
    validate_record,
)
from app.models import sha256_bytes

ARTIFACT = {
    "version": "v1",
    "weights": [[1.0, 0.0], [0.0, 2.0]],
    "bias": [0.0, 0.1],
    "labels": ["defect-A", "defect-B"],
}
FEATURES = [0.2, 0.3]


def _artifact_bytes(doc=ARTIFACT) -> bytes:
    return json.dumps(doc).encode()


def _seed(store: AuditStore, iid="i" * 32):
    data = _artifact_bytes()
    digest = store.archive_artifact_bytes(data)
    record = make_record(
        inference_id=iid,
        accepted_version="v1",
        features=FEATURES,
        label="defect-B",
        score=0.7,
        model_sha256=digest,
        elapsed_ms=1.5,
    )
    store.write_record(record)
    return iid, digest, data


@pytest.fixture()
def store(tmp_path):
    s = AuditStore(tmp_path / "audit")
    s.ensure_dirs()
    return s


def test_record_roundtrip_is_complete_and_canonical(store):
    iid, digest, _ = _seed(store)
    path = store.record_path(iid)
    raw = path.read_bytes()
    assert raw == (
        json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    record, problem = store.read_record(iid)
    assert problem == ""
    assert record["model_sha256"] == digest
    assert record["features"] == FEATURES


def test_no_temporary_files_remain(store):
    _seed(store)
    assert not list(store.records_dir.glob(".*tmp*"))
    assert not list(store.artifacts_dir.glob(".*tmp*"))


def test_atomic_write_leaves_previous_file_intact_on_failure(tmp_path):
    target = tmp_path / "r.json"
    atomic_write(target, b"first")
    with pytest.raises(TypeError):
        atomic_write(target, "not bytes")  # fails while writing the temp file
    assert target.read_bytes() == b"first"
    assert not list(tmp_path.glob(".*tmp*"))


def test_validate_record_rejects_incomplete_and_bad_types():
    good = make_record("a" * 32, "v1", [1.0], "x", 0.5, "b" * 64)
    assert validate_record(good)["model_sha256"] == "b" * 64

    for key in ("inference_id", "accepted_version", "features", "label", "score",
                "model_sha256", "created_at"):
        broken = dict(good)
        del broken[key]
        with pytest.raises(ValueError, match="missing"):
            validate_record(broken)

    with pytest.raises(ValueError, match="score"):
        validate_record({**good, "score": float("nan")})
    with pytest.raises(ValueError, match="model_sha256"):
        validate_record({**good, "model_sha256": "not-a-digest"})
    with pytest.raises(ValueError, match="features"):
        validate_record({**good, "features": []})
    with pytest.raises(ValueError, match="accepted_version"):
        validate_record({**good, "accepted_version": "../etc/passwd"})
    with pytest.raises(ValueError, match="label"):
        validate_record({**good, "label": ""})


def test_make_record_rejects_non_finite_score():
    with pytest.raises(ValueError):
        make_record("a" * 32, "v1", [1.0], "x", float("inf"), "b" * 64)


def test_verify_consistent(store):
    iid, digest, _ = _seed(store)
    result = store.verify(iid)
    assert result.status == STATUS_CONSISTENT
    assert result.ok
    assert result.replay["label"] == "defect-B"
    assert result.replay["score"] == pytest.approx(0.7, abs=SCORE_ABS_TOL)
    assert result.extra["artifact_sha256"] == digest


@pytest.mark.parametrize("iid", ["missing", "../escape", "x" * 200])
def test_unknown_or_invalid_id_is_missing(store, iid):
    result = store.verify(iid)
    assert result.status == STATUS_RECORD_MISSING
    assert result.ok is False
    assert result.record is None


def test_truncated_record_is_incomplete(store):
    iid, _, _ = _seed(store)
    store.record_path(iid).write_bytes(b'{"inference_id": "' + iid.encode() + b'"')
    result = store.verify(iid)
    assert result.status == STATUS_RECORD_INCOMPLETE


def test_record_missing_required_field_is_incomplete(store):
    iid, _, _ = _seed(store)
    doc = json.loads(store.record_path(iid).read_bytes())
    del doc["model_sha256"]
    store.record_path(iid).write_bytes(json.dumps(doc).encode())
    assert store.verify(iid).status == STATUS_RECORD_INCOMPLETE


def test_missing_artifact_is_reported(store):
    iid, digest, _ = _seed(store)
    store.artifact_path(digest).unlink()
    result = store.verify(iid)
    assert result.status == STATUS_ARTIFACT_MISSING
    assert result.ok is False
    assert result.record is not None


def test_tampered_artifact_is_digest_mismatch(store):
    iid, digest, data = _seed(store)
    store.artifact_path(digest).write_bytes(data.replace(b"2.0", b"2.5"))
    result = store.verify(iid)
    assert result.status == STATUS_ARTIFACT_DIGEST_MISMATCH
    assert result.extra["actual_sha256"] != digest


def test_archive_detects_pre_existing_corrupt_content(store):
    data = _artifact_bytes()
    digest = sha256_bytes(data)
    store.artifact_path(digest).write_bytes(b"{}")
    with pytest.raises(AuditError, match="corrupt"):
        store.archive_artifact_bytes(data)


def test_archive_is_content_addressed_and_idempotent(store):
    data = _artifact_bytes()
    first = store.archive_artifact_bytes(data)
    second = store.archive_artifact_bytes(data)
    assert first == second == sha256_bytes(data)
    assert store.artifact_path(first).read_bytes() == data


def test_prediction_mismatch_on_recorded_label(store):
    iid, _, _ = _seed(store)
    doc = json.loads(store.record_path(iid).read_bytes())
    doc["label"] = "defect-A"
    store.record_path(iid).write_bytes(json.dumps(doc).encode())
    result = store.verify(iid)
    assert result.status == STATUS_PREDICTION_MISMATCH
    assert "recorded label" in result.detail
    assert result.replay["label"] == "defect-B"


def test_prediction_mismatch_on_recorded_score(store):
    iid, _, _ = _seed(store)
    doc = json.loads(store.record_path(iid).read_bytes())
    doc["score"] = 0.7001
    store.record_path(iid).write_bytes(json.dumps(doc).encode())
    result = store.verify(iid)
    assert result.status == STATUS_PREDICTION_MISMATCH
    assert "recorded score" in result.detail


def test_prediction_mismatch_on_feature_count(store):
    iid, _, _ = _seed(store)
    doc = json.loads(store.record_path(iid).read_bytes())
    doc["features"] = [0.2]
    store.record_path(iid).write_bytes(json.dumps(doc).encode())
    result = store.verify(iid)
    assert result.status == STATUS_PREDICTION_MISMATCH
    assert "expects 2" in result.detail


def test_archive_invalid_when_correct_digest_but_bad_json(store):
    data = b"not json at all"
    digest = store.archive_artifact_bytes(data)
    record = make_record("c" * 32, "v1", [1.0], "x", 0.5, digest)
    store.write_record(record)
    result = store.verify("c" * 32)
    assert result.status == STATUS_ARTIFACT_INVALID


def test_list_records_newest_first_and_skips_corrupt(store):
    for index, iid in enumerate(["a" * 32, "b" * 32, "c" * 32]):
        data = _artifact_bytes()
        digest = store.archive_artifact_bytes(data)
        record = make_record(iid, "v1", FEATURES, "defect-B", 0.7, digest)
        record["created_at"] = 1000.0 + index
        store.write_record(record)
    store.record_path("d" * 32).write_bytes(b"{broken")
    ids = [record["inference_id"] for record in store.list_records()]
    assert ids == ["c" * 32, "b" * 32, "a" * 32]


def test_write_record_to_unwritable_location_raises(store):
    store.records_dir.rmdir()
    store.records_dir.write_bytes(b"")  # a file where the directory should be
    with pytest.raises(AuditError, match="could not persist"):
        store.write_record(
            make_record("e" * 32, "v1", [1.0], "x", 0.5, "f" * 64)
        )
    # No partial record is left behind.
    assert not (store.root / "records").is_dir() or not any(
        (store.root / "records").glob("*")
    )


def test_record_under_wrong_name_is_incomplete(store):
    iid, _, _ = _seed(store)
    doc = json.loads(store.record_path(iid).read_bytes())
    copy = store.record_path("z" * 32)
    copy.write_bytes(json.dumps(doc).encode())
    result = store.verify("z" * 32)
    assert result.status == STATUS_RECORD_INCOMPLETE
    assert "contains a record for" in result.detail
    # The misnamed copy is not listed in addition to the correct record.
    assert [record["inference_id"] for record in store.list_records()] == [iid]


def test_read_record_rejects_path_traversal(store):
    outside = store.root / "outside.json"
    store.root.mkdir(parents=True, exist_ok=True)
    outside.write_text(json.dumps(make_record("a" * 32, "v1", [1.0], "x", 0.5, "b" * 64)))
    record, problem = store.read_record("../outside")
    assert record is None
    assert "not a valid id" in problem
