"""Consent API. Run: uvicorn --factory services.consent.app:create_app --port 8030"""
import os
from dataclasses import asdict
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.consent.store import Consent, ConsentStore
from services.consent.userdata import AudioStore, EventStore

CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["consent"]


class ConsentIn(BaseModel):
    user_id: str = Field(min_length=1)
    state: str = Field(pattern=r"^[A-Z]{2}$", description="US state, two letters")
    policy_version: str = Field(min_length=1)
    method: str
    # Every scope defaults to off; turning one on happens on its own screen, never with the terms of service.
    record: bool = False
    train_audio: bool = False
    train_text: bool = False


def out(c: Consent) -> dict:
    return {**asdict(c), "active": c.active}


def create_app(var_dir: Path | None = None, ledger_key: str | None = None) -> FastAPI:
    var = Path(var_dir or os.environ.get("VA_VAR_DIR", "var"))
    key = ledger_key or os.environ.get("VA_LEDGER_KEY")
    if not key:
        raise RuntimeError("set VA_LEDGER_KEY (a secret, from the secrets manager) to hash user ids in the ledger")
    consents = ConsentStore(var / "consent.sqlite", ledger_key=key.encode())
    audio, events = AudioStore(var / "user_audio"), EventStore(var / "events.sqlite")
    app = FastAPI(title="consent")

    @app.post("/consents", status_code=201)
    def create(body: ConsentIn) -> dict:
        if body.method not in CONFIG["methods"]:
            raise HTTPException(422, f"method must be one of {CONFIG['methods']}")
        if body.train_audio and body.state in CONFIG["release_required_states"] \
                and body.method != CONFIG["release_method"]:
            raise HTTPException(422, f"training on audio in {body.state} needs a {CONFIG['release_method']}")
        return out(consents.create(**body.model_dump()))

    @app.get("/consents/{consent_id}")
    def get(consent_id: str) -> dict:
        if not (c := consents.get(consent_id)):
            raise HTTPException(404, "no such consent")
        return out(c)

    @app.get("/users/{user_id}/consent")
    def active(user_id: str) -> dict:
        """Session check: the gateway calls this at call start."""
        if not (c := consents.active_for(user_id)):
            raise HTTPException(404, "no active consent")
        return out(c)

    @app.post("/consents/{consent_id}/revoke")
    def revoke(consent_id: str) -> dict:
        if not (c := consents.revoke(consent_id)):
            raise HTTPException(404, "no such consent")
        return out(c)

    @app.post("/users/{user_id}/deletion")
    def delete_user(user_id: str) -> dict:
        """Deletes the user's raw audio and events, revokes their consents and writes the ledger entry
        the monthly retrain uses to exclude them (every retrain starts from the base checkpoint)."""
        consents.revoke_all(user_id)  # first, so a call starting now or still running records nothing new
        ids = consents.consent_ids_for(user_id)
        audio_files, n_events = audio.delete(ids), events.delete(ids)
        return consents.record_deletion(user_id, ids, audio_files, n_events)

    @app.get("/deletion-ledger")
    def ledger() -> list[dict]:
        return consents.ledger()

    return app
