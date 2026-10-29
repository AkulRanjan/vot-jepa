import pytest
from fastapi.testclient import TestClient
from jsonschema import ValidationError

from services.consent.app import create_app
from services.consent.store import ConsentStore
from services.consent.userdata import AudioStore, EventStore

PCM = b"\x00\x00" * 1600  # 100 ms of silence, 16 kHz mono int16


@pytest.fixture
def api(tmp_path):
    return TestClient(create_app(tmp_path, ledger_key="test-key"))


def consent(api, **overrides):
    body = {"user_id": "u-1", "state": "CA", "policy_version": "2026-10", "method": "checkbox", **overrides}
    r = api.post("/consents", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def event(consent_id, **payload):
    return {"event": "turn.completed", "session_id": "s-1", "turn_id": "t-1", "timestamp": "2026-10-24T15:04:05Z",
            "consent_id": consent_id, "language": "en-US", "latency_ms": {}, "payload": payload}


def test_every_scope_defaults_off(api):
    c = consent(api)
    assert (c["record"], c["train_audio"], c["train_text"], c["active"]) == (False, False, False, True)


@pytest.mark.parametrize("state", ["IL", "TX", "WA"])
def test_audio_training_in_release_states_needs_written_release(api, state):
    assert api.post("/consents", json={"user_id": "u", "state": state, "policy_version": "v",
                                       "method": "checkbox", "train_audio": True}).status_code == 422
    assert consent(api, state=state, method="e_signed_release", train_audio=True)["train_audio"]


def test_unknown_method_rejected(api):
    assert api.post("/consents", json={"user_id": "u", "state": "CA", "policy_version": "v",
                                       "method": "verbal"}).status_code == 422


def test_session_check_returns_newest_active_consent(api):
    assert api.get("/users/u-1/consent").status_code == 404
    first = consent(api)
    second = consent(api, train_text=True)
    assert api.get("/users/u-1/consent").json()["consent_id"] == second["consent_id"]
    api.post(f"/consents/{second['consent_id']}/revoke")
    assert api.get("/users/u-1/consent").json()["consent_id"] == first["consent_id"]


def test_no_audio_persisted_without_train_audio(tmp_path):
    store, audio = ConsentStore(tmp_path / "c.sqlite"), AudioStore(tmp_path / "audio")
    off = store.create("u-1", "CA", "v", "checkbox", record=True, train_text=True)
    assert audio.save(None, "s-1", "t-1", PCM, 16_000) is None
    assert audio.save(off, "s-1", "t-1", PCM, 16_000) is None
    no_record = store.create("u-1", "CA", "v", "checkbox", train_audio=True)
    assert audio.save(no_record, "s-1", "t-1", PCM, 16_000) is None  # training consent alone is not consent to record
    on = store.create("u-1", "CA", "v", "checkbox", record=True, train_audio=True)
    revoked = store.revoke(on.consent_id)
    assert audio.save(revoked, "s-1", "t-1", PCM, 16_000) is None
    assert not (tmp_path / "audio").exists()


def test_audio_persisted_with_train_audio_at_16k_only(tmp_path):
    store, audio = ConsentStore(tmp_path / "c.sqlite"), AudioStore(tmp_path / "audio")
    on = store.create("u-1", "CA", "v", "checkbox", record=True, train_audio=True)
    path = audio.save(on, "s-1", "t-1", PCM, 16_000)
    assert path is not None and path.exists() and "u-1" not in str(path)
    with pytest.raises(AssertionError):
        audio.save(on, "s-1", "t-2", PCM, 8_000)


def test_event_store_validates_and_drops_text_without_train_text(tmp_path):
    store, events = ConsentStore(tmp_path / "c.sqlite"), EventStore(tmp_path / "e.sqlite")
    c = store.create("u-1", "CA", "v", "checkbox")
    events.append(event(c.consent_id, transcript_redacted="call <PERSON>", action="act"), c)
    assert events.all()[0]["payload"] == {"action": "act"}
    with pytest.raises(ValueError):
        events.append(event("c-someone-else"), c)
    with pytest.raises(ValidationError):  # raw audio is never accepted in an event
        events.append(event(c.consent_id, audio="UklGR"), c)


def test_deletion_removes_audio_and_events_and_writes_ledger(tmp_path):
    api = TestClient(create_app(tmp_path, ledger_key="test-key"))
    c = consent(api, record=True, train_audio=True, train_text=True)
    store = ConsentStore(tmp_path / "consent.sqlite")
    full = store.get(c["consent_id"])
    AudioStore(tmp_path / "user_audio").save(full, "s-1", "t-1", PCM, 16_000)
    EventStore(tmp_path / "events.sqlite").append(event(c["consent_id"], transcript_redacted="hi"), full)
    other = store.create("u-2", "CA", "v", "checkbox", record=True, train_audio=True)
    AudioStore(tmp_path / "user_audio").save(other, "s-2", "t-1", PCM, 16_000)

    entry = api.post("/users/u-1/deletion").json()

    assert (entry["audio_files_deleted"], entry["events_deleted"]) == (1, 1)
    assert entry["consent_ids"] == [c["consent_id"]] and "u-1" not in entry["user_hash"]
    assert not (tmp_path / "user_audio" / c["consent_id"]).exists()
    assert (tmp_path / "user_audio" / other.consent_id).exists()
    assert api.get("/users/u-1/consent").status_code == 404
    assert api.get("/deletion-ledger").json() == [entry]


def test_purge_refuses_without_ttl(tmp_path):
    with pytest.raises(ValueError):
        AudioStore(tmp_path).purge_older_than(None)


def test_ledger_hash_is_keyed_and_the_service_refuses_to_start_without_a_key(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.delenv("VA_LEDGER_KEY", raising=False)
    with pytest.raises(RuntimeError, match="VA_LEDGER_KEY"):
        create_app(tmp_path)
    api = TestClient(create_app(tmp_path, ledger_key="test-key"))
    entry = api.post("/users/u-1/deletion").json()
    assert entry["user_hash"] != hashlib.sha256(b"u-1").hexdigest()  # not reversible by hashing candidate ids
    with pytest.raises(ValueError):
        ConsentStore(tmp_path / "other.sqlite").record_deletion("u-1", [], 0, 0)
