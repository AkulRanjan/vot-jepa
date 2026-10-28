"""Gateway processors under Pipecat's own test harness. Decision providers and the realtime ASR server are stand-ins
here (unit tests); tests/integration runs the real models."""
import asyncio
import base64
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test
from websockets.asyncio.server import serve

from services.consent.store import ConsentStore
from services.consent.userdata import AudioStore, EventStore
from services.decision import settings
from services.decision.provider import Decision, DecisionRequest
from services.gateway.latency import stages
from services.gateway.processors import AudioFormatGuard, DecisionGate, TurnAudioBuffer, TurnRouter, tool_handler
from services.gateway.session import Session
from services.gateway.stt import VllmRealtimeSTTService

RATE = 16_000
CHUNK = b"\x01\x00" * 320  # 20 ms of 16 kHz mono int16
ARGS = {"recipient": "Maria", "body": "running late", "channel": "sms"}


def session(tmp_path, consent=None, policy=None) -> Session:
    return Session(session_id="s-1", consent=consent, language="en-US", events=EventStore(tmp_path / "e.sqlite"),
                   audio=AudioStore(tmp_path / "audio"), policy=policy or settings.load())


def decision(**kw) -> Decision:
    base = dict(tool="send_message", tool_confidence=0.95, action="act", action_confidence=0.9,
                needs_system2=False, provider="fixed", latency_ms=5.0)
    return Decision(**{**base, **kw})  # type: ignore[arg-type]


class Fixed:
    name = "fixed"

    def __init__(self, d: Decision):
        self.d = d
        self.requests: list[DecisionRequest] = []

    async def decide(self, req, timeout_ms):
        self.requests.append(req)
        return self.d


async def decide_turn(s: Session, turn: int, **kw):
    async def ready() -> Decision:
        return decision(**kw)
    s.turn, s.decision = turn, asyncio.ensure_future(ready())


# --- consent at the gateway: audio is persisted only with train_audio ---

@pytest.mark.parametrize("scopes, saved", [(None, 0), ({"record": True, "train_text": True}, 0),
                                           ({"train_audio": True}, 1)])
def test_gateway_persists_turn_audio_only_with_train_audio(tmp_path, scopes, saved):
    consent = ConsentStore(tmp_path / "c.sqlite").create("u", "CA", "v", "checkbox", **scopes) if scopes else None
    s = session(tmp_path, consent)
    s.audio_buffer.extend(CHUNK * 10)
    router = TurnRouter(s, Fixed(decision()), ("send_message",), 250, RATE)
    ctx = LLMContext(messages=[{"role": "user", "content": "text Maria"}])
    asyncio.run(run_test(router, frames_to_send=[LLMContextFrame(context=ctx)], expected_down_frames=[LLMContextFrame]))
    assert len(list((tmp_path / "audio").rglob("*.wav"))) == saved


def test_router_sends_audio_to_talker_and_keeps_history_as_text(tmp_path):
    s = session(tmp_path)
    decider = Fixed(decision())
    router = TurnRouter(s, decider, ("send_message",), 250, RATE)
    ctx = LLMContext(messages=[{"role": "user", "content": "first turn"}])

    async def two_turns():
        s.audio_buffer.extend(CHUNK)
        await router._new_turn(LLMContextFrame(context=ctx))
        assert ctx.messages[-1]["content"][0]["type"] == "input_audio"
        await s.decision
        ctx.add_message({"role": "assistant", "content": "ok"})
        ctx.add_message({"role": "user", "content": "second turn"})
        s.audio_buffer.extend(CHUNK)
        await router._new_turn(LLMContextFrame(context=ctx))
        await s.decision

    asyncio.run(two_turns())
    assert ctx.messages[0] == {"role": "user", "content": "first turn"}
    assert ctx.messages[-1]["content"][0]["type"] == "input_audio"
    assert [r.transcript for r in decider.requests] == ["first turn", "second turn"]
    assert [r.turn_id for r in decider.requests] == ["t-1", "t-2"]
    assert s.audio_buffer == bytearray()


# --- tool calls run only when the policy allows it ---

def executed(s: Session) -> list[dict]:
    return [c for c in s.tool_calls if c["status"] == "done"]


def call(s: Session, args=ARGS, name="send_message"):
    results = []

    async def result_callback(result, **_):
        results.append(result)

    params = SimpleNamespace(function_name=name, arguments=args, result_callback=result_callback)
    return tool_handler(s)(params), results  # type: ignore[arg-type]


def run_call(s, turn, args=ARGS, **kw):
    async def go():
        await decide_turn(s, turn, **kw)
        coro, results = call(s, args)
        await coro
        return results[0]["status"]
    return asyncio.run(go())


def test_confirm_required_tool_is_never_auto_executed_but_runs_after_confirmation(tmp_path):
    s = session(tmp_path)
    assert run_call(s, 1, tool_confidence=0.99) == "needs_confirmation"
    assert not executed(s)
    # Next turn the user says "yes": the decision is unsure, but the Talker repeats the exact call.
    assert run_call(s, 2, tool=None, tool_confidence=0.3) == "done"
    assert executed(s) == [{"turn": 2, "tool": "send_message", "arguments": ARGS, "status": "done"}]


def test_confirmation_covers_only_the_exact_call_on_the_next_turn(tmp_path):
    s = session(tmp_path)
    run_call(s, 1)
    assert run_call(s, 2, args={**ARGS, "recipient": "Mallory"}, tool=None, tool_confidence=0.3) != "done"
    run_call(s, 3)
    assert run_call(s, 5, tool=None, tool_confidence=0.3) != "done"  # a turn went by: confirmation expired
    assert not executed(s)


def test_act_executes_tools_that_need_no_confirmation(tmp_path):
    s = session(tmp_path, policy=replace(settings.load(), confirm_required_tools=frozenset()))
    assert run_call(s, 1) == "done"


@pytest.mark.parametrize("kw, status", [({"tool_confidence": 0.2}, "needs_clarification"),
                                        ({"action": "ignore"}, "not_executed"),
                                        ({"needs_system2": True}, "not_executed")])
def test_low_confidence_ignore_and_delegate_never_execute(tmp_path, kw, status):
    s = session(tmp_path, policy=replace(settings.load(), confirm_required_tools=frozenset()))
    assert run_call(s, 1, **kw) == status
    assert not executed(s)


# --- the gate holds the Talker's speech until the decision is in ---

REPLY = [LLMFullResponseStartFrame(), LLMTextFrame("Sure, sending it."), LLMFullResponseEndFrame()]


@pytest.mark.parametrize("kw, expected", [
    ({}, [LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame]),
    ({"action": "ignore"}, [LLMFullResponseStartFrame, LLMFullResponseEndFrame]),
    ({"needs_system2": True}, [TTSSpeakFrame, LLMFullResponseStartFrame, LLMFullResponseEndFrame]),
])
def test_decision_gate(tmp_path, kw, expected):
    s = session(tmp_path)

    async def go():
        await decide_turn(s, 1, **kw)
        return await run_test(DecisionGate(s, {"en": "One second."}), frames_to_send=REPLY,
                              expected_down_frames=expected)

    down, _ = asyncio.run(go())
    assert [e["event"] for e in s.events.all()][-1] in ("turn.decided", "turn.delegated")


# --- audio format at the boundaries ---

def test_audio_guard_stops_wrong_sample_rate():
    down, up = asyncio.run(asyncio.wait_for(run_test(
        AudioFormatGuard(RATE, "transport input"),
        frames_to_send=[InputAudioRawFrame(CHUNK, RATE, 1), InputAudioRawFrame(CHUNK, 8000, 1)],
    ), 10))
    assert [f.sample_rate for f in down if isinstance(f, InputAudioRawFrame)] == [RATE]
    assert any(isinstance(f, ErrorFrame) and "8000 Hz" in f.error for f in up)


def test_turn_audio_buffer_keeps_preroll_from_turn_start(tmp_path):
    s = session(tmp_path)
    frames = [InputAudioRawFrame(CHUNK, RATE, 1)] * 50 + [UserStartedSpeakingFrame()] + \
        [InputAudioRawFrame(CHUNK, RATE, 1)] * 5
    asyncio.run(run_test(TurnAudioBuffer(s, RATE, preroll_secs=0.5, max_secs=30), frames_to_send=frames))
    assert len(s.audio_buffer) == len(CHUNK) * (25 + 5)


def test_latency_stages():
    t = {"speech_end": 0, "turn_end": 250, "first_token": 550, "first_audio": 700}
    assert stages(t) == {"turn_end": 250, "end_to_end": 700, "talker_first_token": 300, "tts_first_audio": 150}


# --- ASR client against a stand-in that follows vLLM 0.31.0's realtime protocol ---

async def fake_vllm_realtime(ws):
    """Mirrors vllm/entrypoints/speech_to_text/realtime/connection.py: commit(false) starts one generation that
    consumes queued audio; commit(true) ends it; done carries the text; the queue is cleared afterwards.
    The 'transcript' is the number of audio bytes the generation consumed, so tests can count lost audio."""
    queue: asyncio.Queue = asyncio.Queue()
    state = {"model": None, "gen": None}

    async def generation():
        consumed = 0
        while (chunk := await queue.get()) is not None:
            consumed += len(chunk)
            await ws.send(json.dumps({"type": "transcription.delta", "delta": "."}))
        await asyncio.sleep(0.05)  # finishing takes a moment, so the user can start talking again meanwhile
        await ws.send(json.dumps({"type": "transcription.done", "text": f"bytes={consumed}"}))
        while not queue.empty():
            queue.get_nowait()

    await ws.send(json.dumps({"type": "session.created", "id": "sess-1", "created": 0}))
    async for message in ws:
        event = json.loads(message)
        if event["type"] == "session.update":
            state["model"] = event["model"]
        elif event["type"] == "input_audio_buffer.append":
            queue.put_nowait(base64.b64decode(event["audio"]))
        elif event["type"] == "input_audio_buffer.commit":
            assert state["model"], "commit before session.update"
            if event.get("final"):
                queue.put_nowait(None)
            elif state["gen"] is None or state["gen"].done():
                state["gen"] = asyncio.create_task(generation())


def test_stt_streams_preroll_and_loses_no_audio_when_user_resumes_early():
    audio = [InputAudioRawFrame(CHUNK, RATE, 1)]
    frames = (
        [SleepFrame(0.3)]  # the client connects in the background
        + audio * 50                                   # 1 s before speech: only 0.5 s pre-roll is kept
        + [VADUserStartedSpeakingFrame()] + audio * 10
        + [VADUserStoppedSpeakingFrame(), VADUserStartedSpeakingFrame()]  # resumes before done arrives
        + audio * 5 + [VADUserStoppedSpeakingFrame(), SleepFrame(0.5)]
    )

    async def go():
        async with serve(fake_vllm_realtime, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            stt = VllmRealtimeSTTService(url=f"ws://127.0.0.1:{port}", model="voxtral-realtime",
                                         preroll_secs=0.5, connect_timeout_secs=2, reconnect_secs=5)
            down, _ = await run_test(stt, frames_to_send=frames, pipeline_params=None)
        return [f.text for f in down if isinstance(f, TranscriptionFrame)]

    texts = asyncio.run(asyncio.wait_for(go(), 20))
    sizes = [int(t.split("=")[1]) for t in texts]
    assert sizes == [len(CHUNK) * (25 + 10), len(CHUNK) * 5]
