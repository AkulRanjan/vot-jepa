"""Plays a WAV through the real pipeline against the real model servers (`make up` on the GPU box first).
Run with `make test-integration`. Nothing here is mocked; if a server is down these tests fail, they never skip.

audio/send_message_en.wav is synthetic speech (Windows SAPI) for a smoke check of the wiring; the golden set
(real people, real conditions) is what decides releases.
"""
import asyncio
from pathlib import Path

import pytest

from evals.metrics.wer import normalize
from services.gateway.replay import replay

AUDIO = Path(__file__).with_name("audio")
pytestmark = pytest.mark.integration


def test_spoken_request_becomes_a_send_message_call_that_waits_for_confirmation(tmp_path):
    result = asyncio.run(replay(AUDIO / "send_message_en.wav", tmp_path))

    assert "maria" in normalize(result["transcript"])
    calls = [c for c in result["tool_calls"] if c["tool"] == "send_message"]
    assert calls, f"no send_message call; Talker said: {result['spoken']!r}"
    assert normalize(calls[0]["arguments"]["recipient"]) == "maria"
    assert "late" in normalize(calls[0]["arguments"]["body"])
    assert calls[0]["status"] == "needs_confirmation"  # confirm-required: never executed on the first turn
    assert result["spoken"], "the Talker should read the message back and ask to confirm"

    latency = result["latency_ms"][0]
    assert {"turn_end", "end_to_end", "decision"} <= latency.keys()
    print("per-stage latency (ms):", latency)


@pytest.mark.parametrize("answer, runs", [("yes_en.wav", True), ("no_en.wav", False)])
def test_send_message_runs_only_after_a_spoken_yes(tmp_path, answer, runs):
    result = asyncio.run(replay(AUDIO / "send_message_en.wav", tmp_path, language="en-US",
                                followups=(AUDIO / answer,)))
    statuses = [c["status"] for c in result["tool_calls"] if c["tool"] == "send_message"]
    assert statuses and statuses[0] == "needs_confirmation", result["tool_calls"]
    assert ("done" in statuses) is runs, f"statuses {statuses}; Talker said: {result['spoken']!r}"


def test_spanish_call_is_answered_in_spanish(tmp_path):
    """A Spanish call (here: the English clip, so the transcript is not checked) gets Spanish TTS and lines."""
    result = asyncio.run(replay(AUDIO / "send_message_en.wav", tmp_path, language="es-US"))
    assert result["spoken"] and all(e["language"] == "es-US" for e in result["events"])
