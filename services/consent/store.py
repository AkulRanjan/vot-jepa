"""Consent records and the deletion ledger (SQLite).

shortcut: one local SQLite file, fine for a single gateway box; move to Postgres before running more than one replica.
"""
import hashlib
import hmac
import json
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DDL = """
CREATE TABLE IF NOT EXISTS consents (
    consent_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    record INTEGER NOT NULL DEFAULT 0,
    train_audio INTEGER NOT NULL DEFAULT 0,
    train_text INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    method TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT
);
CREATE INDEX IF NOT EXISTS consents_user ON consents(user_id);
CREATE TABLE IF NOT EXISTS deletion_ledger (
    ledger_id TEXT PRIMARY KEY,
    user_hash TEXT NOT NULL,
    consent_ids TEXT NOT NULL,
    requested_at TEXT NOT NULL,
    audio_files_deleted INTEGER NOT NULL,
    events_deleted INTEGER NOT NULL
);
"""
COLUMNS = "consent_id, user_id, record, train_audio, train_text, state, policy_version, method, created_at, revoked_at"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class Consent:
    consent_id: str
    user_id: str
    record: bool
    train_audio: bool
    train_text: bool
    state: str
    policy_version: str
    method: str
    created_at: str
    revoked_at: str | None

    @property
    def active(self) -> bool:
        return self.revoked_at is None


def _row(r: tuple) -> Consent:
    return Consent(r[0], r[1], bool(r[2]), bool(r[3]), bool(r[4]), *r[5:])


class ConsentStore:
    def __init__(self, db_path: Path, ledger_key: bytes | None = None):
        self.db_path, self._ledger_key = Path(db_path), ledger_key
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.executescript(DDL)

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def create(self, user_id: str, state: str, policy_version: str, method: str, *,
               record: bool = False, train_audio: bool = False, train_text: bool = False) -> Consent:
        c = Consent(f"c-{uuid.uuid4().hex}", user_id, record, train_audio, train_text,
                    state, policy_version, method, now(), None)
        with closing(self._db()) as db, db:
            db.execute(f"INSERT INTO consents ({COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (c.consent_id, c.user_id, c.record, c.train_audio, c.train_text,
                        c.state, c.policy_version, c.method, c.created_at, c.revoked_at))
        return c

    def get(self, consent_id: str) -> Consent | None:
        with closing(self._db()) as db:
            r = db.execute(f"SELECT {COLUMNS} FROM consents WHERE consent_id = ?", (consent_id,)).fetchone()
        return _row(r) if r else None

    def active_for(self, user_id: str) -> Consent | None:
        """The user's newest unrevoked consent: what the gateway applies to a new session."""
        with closing(self._db()) as db:
            r = db.execute(
                f"SELECT {COLUMNS} FROM consents WHERE user_id = ? AND revoked_at IS NULL "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1", (user_id,)).fetchone()
        return _row(r) if r else None

    def consent_ids_for(self, user_id: str) -> list[str]:
        with closing(self._db()) as db:
            return [r[0] for r in db.execute("SELECT consent_id FROM consents WHERE user_id = ?", (user_id,))]

    def revoke(self, consent_id: str) -> Consent | None:
        with closing(self._db()) as db, db:
            db.execute("UPDATE consents SET revoked_at = ? WHERE consent_id = ? AND revoked_at IS NULL",
                       (now(), consent_id))
        return self.get(consent_id)

    def revoke_all(self, user_id: str) -> None:
        with closing(self._db()) as db, db:
            db.execute("UPDATE consents SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL", (now(), user_id))

    def record_deletion(self, user_id: str, consent_ids: list[str], audio_files: int, events: int) -> dict:
        if not self._ledger_key:
            raise ValueError("the deletion ledger needs a key: a plain hash of a phone or email id is reversible")
        entry = {
            "ledger_id": f"del-{uuid.uuid4().hex}",
            "user_hash": hmac.new(self._ledger_key, user_id.encode(), hashlib.sha256).hexdigest(),
            "consent_ids": consent_ids,
            "requested_at": now(),
            "audio_files_deleted": audio_files,
            "events_deleted": events,
        }
        with closing(self._db()) as db, db:
            db.execute("INSERT INTO deletion_ledger VALUES (?,?,?,?,?,?)",
                       (entry["ledger_id"], entry["user_hash"], json.dumps(consent_ids), entry["requested_at"],
                        audio_files, events))
        return entry

    def ledger(self) -> list[dict]:
        """Read by the monthly retrain: every consent_id listed here is excluded from training manifests."""
        with closing(self._db()) as db:
            rows = db.execute("SELECT * FROM deletion_ledger ORDER BY requested_at").fetchall()
        keys = ("ledger_id", "user_hash", "consent_ids", "requested_at", "audio_files_deleted", "events_deleted")
        return [{**dict(zip(keys, r, strict=True)), "consent_ids": json.loads(r[2])} for r in rows]
