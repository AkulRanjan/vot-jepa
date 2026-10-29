"""The only two places user data lands in Phase 1: turn audio and events. Every write goes through consent."""
import json
import shutil
import sqlite3
import time
import wave
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

from jsonschema import Draft202012Validator

from services.consent.store import Consent

EVENT_SCHEMA = json.loads((Path(__file__).resolve().parents[2] / "contracts/events.schema.json").read_text("utf-8"))
_validate_event = Draft202012Validator(EVENT_SCHEMA).validate
SAMPLE_RATE = 16_000


def may_persist_audio(consent: Consent | None) -> bool:
    # Keeping a recording needs consent to record it as well as to train on it (counsel to confirm).
    return consent is not None and consent.active and consent.record and consent.train_audio


def may_keep_text(consent: Consent | None) -> bool:
    return consent is not None and consent.active and consent.train_text


class AudioStore:
    """WAV files under <root>/<consent_id>/<session_id>/<turn_id>.wav: no user ids in paths."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def save(
        self, consent: Consent | None, session_id: str, turn_id: str, pcm16: bytes, sample_rate: int
    ) -> Path | None:
        if not may_persist_audio(consent):
            return None
        assert consent is not None
        assert sample_rate == SAMPLE_RATE, f"audio store expects {SAMPLE_RATE} Hz mono, got {sample_rate}"
        path = self.root / consent.consent_id / session_id / f"{turn_id}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm16)
        return path

    def delete(self, consent_ids: Iterable[str]) -> int:
        removed = 0
        for cid in consent_ids:
            folder = self.root / cid
            if folder.is_dir():
                removed += sum(1 for p in folder.rglob("*") if p.is_file())
                shutil.rmtree(folder)
        return removed

    def purge_older_than(self, ttl_days: float | None) -> int:
        if ttl_days is None:
            raise ValueError("raw_audio_ttl_days is not set; counsel sets it in services/consent/config.yaml")
        cutoff = time.time() - ttl_days * 86_400
        old = [p for p in self.root.rglob("*.wav") if p.stat().st_mtime < cutoff]
        for p in old:
            p.unlink()
        return len(old)


class EventStore:
    """Consent gate in front of the event store. Phase 1 stands in for the bus with local SQLite."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS events "
                "(consent_id TEXT, session_id TEXT NOT NULL, timestamp TEXT NOT NULL, body TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS events_consent ON events(consent_id)")

    def append(self, event: dict, consent: Consent | None) -> None:
        _validate_event(event)
        if event["consent_id"] != (consent.consent_id if consent else None):
            raise ValueError("event consent_id does not match the session's consent")
        if not may_keep_text(consent) and "transcript_redacted" in event.get("payload", {}):
            event = {**event, "payload": {k: v for k, v in event["payload"].items() if k != "transcript_redacted"}}
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?)",
                (event["consent_id"], event["session_id"], event["timestamp"], json.dumps(event)),
            )

    def all(self) -> list[dict]:
        with closing(sqlite3.connect(self.db_path)) as db:
            return [json.loads(row[0]) for row in db.execute("SELECT body FROM events ORDER BY rowid")]

    def delete(self, consent_ids: Iterable[str]) -> int:
        ids = list(consent_ids)
        with closing(sqlite3.connect(self.db_path)) as db, db:
            marks = ",".join("?" * len(ids))
            return db.execute(f"DELETE FROM events WHERE consent_id IN ({marks})", ids).rowcount if ids else 0
