"""Decision service (HTTP/JSON). Run: uvicorn --factory services.decision.app:create_app --port 8010"""
import json
from dataclasses import asdict

from fastapi import Body, FastAPI, HTTPException
from jsonschema import Draft202012Validator

from services.decision import settings
from services.decision.fallback import with_timeout_fallback
from services.decision.provider import DecisionProvider, DecisionRequest
from services.decision.providers.open import OpenDecisionProvider

SCHEMA = json.loads((settings.ROOT / "contracts/decision.schema.json").read_text("utf-8"))
REQUEST = Draft202012Validator({"$defs": SCHEMA["$defs"], "$ref": "#/$defs/DecisionRequest"})


def create_app(provider: DecisionProvider | None = None, cfg: settings.DecisionConfig | None = None) -> FastAPI:
    cfg = cfg or settings.load()
    if provider is None:
        if cfg.provider != "open":
            raise ValueError(f"provider {cfg.provider!r} is not built yet; v1 ships only 'open'")
        provider = OpenDecisionProvider(cfg.open)
    chosen = provider
    app = FastAPI(title="decision")

    @app.post("/decide")
    async def decide(body: dict = Body(...)) -> dict:  # noqa: B008  (FastAPI's documented idiom)
        if errors := [e.message for e in REQUEST.iter_errors(body)]:
            raise HTTPException(422, errors)
        req = DecisionRequest(**{**body, "tool_names": tuple(body["tool_names"]),
                                 "history": tuple(body.get("history", ()))})
        return asdict(await with_timeout_fallback(chosen, req, cfg.provider_timeout_ms))

    @app.get("/health")
    def health() -> dict:
        return {"provider": chosen.name}

    return app
