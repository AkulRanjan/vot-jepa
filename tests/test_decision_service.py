import asyncio
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from services.decision import settings
from services.decision.app import create_app
from services.decision.fallback import with_timeout_fallback
from services.decision.provider import Decision, DecisionRequest
from services.decision.providers.open import OpenDecisionProvider, scale

REQ = DecisionRequest(session_id="s", turn_id="t", transcript="text Maria I'm late", language="en-US",
                      audio_cues={"turn_end": 0.9}, tool_names=("send_message", "set_timer"))
GOOD = Decision(tool="send_message", tool_confidence=0.9, action="act", action_confidence=0.9,
                needs_system2=False, provider="stub", latency_ms=1.0)


class Stub:
    name = "stub"

    def __init__(self, result=GOOD, delay=0.0, error=None):
        self.result, self.delay, self.error = result, delay, error

    async def decide(self, req, timeout_ms):
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.result


@pytest.mark.parametrize(
    "provider",
    [Stub(delay=0.5), Stub(error=RuntimeError("down")), Stub(result=replace(GOOD, tool="wire_money")),
     Stub(result=replace(GOOD, tool_confidence=1.7))],
    ids=["slow", "error", "tool-not-allow-listed", "bad-confidence"],
)
def test_fallback_answers_clarify(provider):
    d = asyncio.run(with_timeout_fallback(provider, REQ, timeout_ms=50))
    assert (d.action, d.provider, d.tool) == ("clarify", "fallback", None)
    assert d.latency_ms < 400


def test_fallback_passes_good_decisions_through():
    assert asyncio.run(with_timeout_fallback(Stub(), REQ, timeout_ms=50)) == GOOD


def test_confirm_required_tools_come_from_contracts():
    assert settings.load().confirm_required_tools == {"send_message"}


class FakeOpenAI:
    """Stands in for the vLLM server in unit tests only; integration tests use the real server."""

    def __init__(self, tool="send_message", route="respond", p=0.8, logprobs=True):
        self.calls, self.tool, self.route, self.lp, self.logprobs = [], tool, route, math.log(p), logprobs
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kw):
        self.calls.append(kw)
        choices = kw["extra_body"]["structured_outputs"]["choice"]
        answer = self.route if "respond" in choices else self.tool
        lp = SimpleNamespace(content=[SimpleNamespace(logprob=self.lp)]) if self.logprobs else None
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer), logprobs=lp)])


def provider(**kw):
    return OpenDecisionProvider(settings.load().open, client=FakeOpenAI(**kw))  # type: ignore[arg-type]


def test_open_provider_maps_answers_and_confidence():
    p = provider()
    d = asyncio.run(p.decide(REQ, 200))
    assert (d.tool, d.action, d.needs_system2, d.provider) == ("send_message", "act", False, "open")
    assert d.tool_confidence == pytest.approx(0.8) and d.action_confidence == pytest.approx(0.8)
    tool_call = next(c for c in p.client.calls if "none" in c["extra_body"]["structured_outputs"]["choice"])
    assert tool_call["extra_body"]["structured_outputs"]["choice"] == ["send_message", "set_timer", "none"]
    assert "send_message: Send a text message" in tool_call["messages"][0]["content"]


@pytest.mark.parametrize("route, action", [("delegate", "delegate"), ("ignore", "ignore")])
def test_open_provider_routes(route, action):
    d = asyncio.run(provider(tool="none", route=route).decide(REQ, 200))
    assert (d.tool, d.action, d.needs_system2) == (None, action, route == "delegate")


def test_open_provider_refuses_to_invent_confidence():
    with pytest.raises(ValueError):
        asyncio.run(provider(logprobs=False).decide(REQ, 200))


def test_temperature_scaling():
    assert scale(0.8, 1.0) == pytest.approx(0.8)
    assert 0.5 < scale(0.8, 2.0) < 0.8 < scale(0.8, 0.5) < 1


def test_decide_endpoint_validates_and_falls_back():
    api = TestClient(create_app(provider=Stub(delay=1.0), cfg=settings.load()))
    body = {"session_id": "s", "turn_id": "t", "transcript": "hi", "language": "en-US",
            "audio_cues": {}, "tool_names": ["send_message"]}
    assert api.post("/decide", json={**body, "language": "English!"}).status_code == 422
    r = api.post("/decide", json=body)
    assert r.status_code == 200 and r.json()["action"] == "clarify" and r.json()["provider"] == "fallback"
