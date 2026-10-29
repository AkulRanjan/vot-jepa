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
from services.gateway.bot import CFG as GATEWAY
from services.gateway.latency import stages
from services.gateway.processors import (
    INAUDIBLE,
    AudioFormatGuard,
    DecisionGate,
    TurnAudioBuffer,
    TurnRouter,
    affirmative,
    tool_handler,
)
from services.gateway.session import Session
from services.gateway.stt import VllmRealtimeSTTService
from services.gateway.system2 import DelegateFrame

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


# --- consent at the gateway: audio is persisted only with record + train_audio, after the notice ---

def route_turn(s: Session, router: TurnRouter, ctx: LLMContext):
    async def go():
        await run_test(router, frames_to_send=[LLMContextFrame(context=ctx)], expected_down_frames=[LLMContextFrame])
        await s.flush()  # the save runs in the background, after the frame went on to the Talker
    asyncio.run(go())


@pytest.mark.parametrize("scopes, notice_done, saved", [
    (None, True, 0),
    ({"record": True, "train_text": True}, True, 0),
    ({"train_audio": True}, True, 0),                    # training consent alone is not consent to record
    ({"record": True, "train_audio": True}, False, 0),  # the recording notice has not finished
    ({"record": True, "train_audio": True}, True, 1),
])
def test_gateway_persists_turn_audio_only_with_consent_after_the_notice(tmp_path, scopes, notice_done, saved):
    consent = ConsentStore(tmp_path / "c.sqlite").create("u", "CA", "v", "checkbox", **scopes) if scopes else None
    s = session(tmp_path, consent)
    s.notice_done = s.turn_recordable = notice_done
    s.audio_buffer.extend(CHUNK * 10)
    route_turn(s, TurnRouter(s, Fixed(decision()), ("send_message",), 250, RATE),
               LLMContext(messages=[{"role": "user", "content": "text Maria"}]))
    assert len(list((tmp_path / "audio").rglob("*.wav"))) == saved


def test_gateway_stops_recording_when_consent_is_revoked_mid_call(tmp_path):
    store = ConsentStore(tmp_path / "c.sqlite")
    consent = store.create("u", "CA", "v", "checkbox", record=True, train_audio=True)
    s = session(tmp_path, consent)
    s.notice_done = s.turn_recordable = True

    async def latest(user_id):
        return store.active_for(user_id)
    s.consent_source = latest
    store.revoke(consent.consent_id)  # e.g. a deletion request while the call is live
    s.audio_buffer.extend(CHUNK * 10)
    route_turn(s, TurnRouter(s, Fixed(decision()), ("send_message",), 250, RATE),
               LLMContext(messages=[{"role": "user", "content": "text Maria"}]))
    assert not list((tmp_path / "audio").rglob("*.wav")) and s.consent is None


def test_a_turn_that_started_during_the_notice_is_never_kept(tmp_path):
    consent = ConsentStore(tmp_path / "c.sqlite").create("u", "CA", "v", "checkbox", record=True, train_audio=True)
    s = session(tmp_path, consent)
    buffer = TurnAudioBuffer(s, RATE, preroll_secs=0.5, max_secs=30)

    async def go():
        # The user starts talking while the notice plays, and the notice ends before the turn does.
        await run_test(buffer, frames_to_send=[UserStartedSpeakingFrame(), InputAudioRawFrame(CHUNK, RATE, 1)])
        s.notice_done = True
        await run_test(TurnRouter(s, Fixed(decision()), ("send_message",), 250, RATE),
                       frames_to_send=[LLMContextFrame(context=LLMContext(messages=[{"role": "user",
                                                                                     "content": "hi"}]))])
        await s.flush()

    asyncio.run(go())
    assert not list((tmp_path / "audio").rglob("*.wav"))


def test_router_sends_audio_to_talker_and_keeps_history_as_text(tmp_path):
    s = session(tmp_path)
    decider = Fixed(decision())
    router = TurnRouter(s, decider, ("send_message",), 250, RATE)
    ctx = LLMContext(messages=[{"role": "user", "content": "first turn"}])

    async def two_turns():
        s.audio_buffer.extend(CHUNK)
        router._new_turn(LLMContextFrame(context=ctx))
        assert ctx.messages[-1]["content"][0]["type"] == "input_audio"
        await s.decision
        ctx.add_message({"role": "assistant", "content": "ok"})
        ctx.add_message({"role": "user", "content": "second turn"})
        s.audio_buffer.extend(CHUNK)
        router._new_turn(LLMContextFrame(context=ctx))
        await s.decision

    asyncio.run(two_turns())
    assert ctx.messages[0] == {"role": "user", "content": "first turn"}
    assert ctx.messages[-1]["content"][0]["type"] == "input_audio"
    assert [r.transcript for r in decider.requests] == ["first turn", "second turn"]
    assert [r.turn_id for r in decider.requests] == ["t-1", "t-2"]
    assert s.audio_buffer == bytearray()


def test_router_never_overwrites_a_non_user_message(tmp_path):
    """Pipecat's empty-turn recovery pushes a context ending in its own prompt: no transcript, nothing replaced."""
    s = session(tmp_path)
    router = TurnRouter(s, Fixed(decision()), ("send_message",), 250, RATE)
    ctx = LLMContext(messages=[{"role": "user", "content": ""}])

    async def go():
        s.audio_buffer.extend(CHUNK)
        router._new_turn(LLMContextFrame(context=ctx))  # a turn whose transcript came back empty
        await s.decision
        ctx.add_message({"role": "developer", "content": "The user said nothing; continue."})
        s.audio_buffer.extend(CHUNK)
        router._new_turn(LLMContextFrame(context=ctx))
        await s.decision

    asyncio.run(go())
    assert ctx.messages[0] == {"role": "user", "content": INAUDIBLE}  # never an empty user message (a Talker 400)
    assert ctx.messages[-1]["role"] == "developer" and s.transcript == ""


def test_decision_latency_is_the_gateway_round_trip(tmp_path):
    s = session(tmp_path)

    class Slow(Fixed):
        async def decide(self, req, timeout_ms):
            await asyncio.sleep(0.05)
            return self.d

    async def go():
        TurnRouter(s, Slow(decision(latency_ms=1.0)), ("send_message",), 250, RATE)._new_turn(
            LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "hi"}])))
        return await s.decision

    assert asyncio.run(go()).latency_ms >= 50


# --- tool calls run only when the policy allows it ---

def executed(s: Session) -> list[dict]:
    return [c for c in s.tool_calls if c["status"] == "done"]


def call(s: Session, args=ARGS, name="send_message"):
    results = []

    async def result_callback(result, **_):
        results.append(result)

    params = SimpleNamespace(function_name=name, arguments=args, result_callback=result_callback)
    handler = tool_handler(s, ("send_message",), GATEWAY["confirm_words"])
    return handler(params), results  # type: ignore[arg-type]


def run_call(s, turn, args=ARGS, transcript="text Maria I'm running late", name="send_message", **kw):
    async def go():
        await decide_turn(s, turn, **kw)
        s.transcript = transcript
        coro, results = call(s, args, name)
        await coro
        await s.flush()
        return results[0]["status"]
    return asyncio.run(go())


def test_confirm_required_tool_is_never_auto_executed_but_runs_after_confirmation(tmp_path):
    s = session(tmp_path)
    assert run_call(s, 1, tool_confidence=0.99) == "needs_confirmation"
    assert not executed(s)
    # Next turn the user says "yes": the decision is unsure, but the Talker repeats the exact call.
    assert run_call(s, 2, transcript="Yes, send it.", tool=None, tool_confidence=0.3) == "done"
    assert executed(s) == [{"turn": 2, "tool": "send_message", "arguments": ARGS, "status": "done"}]


@pytest.mark.parametrize("reply", ["", "No.", "yes, wait, change it", "hmm", "who is this"])
def test_confirmation_needs_an_explicit_yes(tmp_path, reply):
    """A cough, a no, or noise on the confirmation turn never runs the call, even if the Talker repeats it."""
    s = session(tmp_path)
    run_call(s, 1)
    assert run_call(s, 2, transcript=reply, tool=None, tool_confidence=0.3) != "done"
    assert not executed(s)


def test_confirmation_covers_only_the_exact_call_on_the_next_turn(tmp_path):
    s = session(tmp_path)
    run_call(s, 1)
    assert run_call(s, 2, args={**ARGS, "recipient": "Mallory"}, transcript="yes", tool=None,
                    tool_confidence=0.3) != "done"
    run_call(s, 3)
    assert run_call(s, 5, transcript="yes", tool=None, tool_confidence=0.3) != "done"  # a turn went by: expired
    assert not executed(s)


def test_spanish_confirmation(tmp_path):
    s = replace(session(tmp_path), language="es-US")
    run_call(s, 1)
    assert run_call(s, 2, transcript="Sí, envíalo.", tool=None, tool_confidence=0.3) == "done"


@pytest.mark.parametrize("name, args, status", [
    ("transfer_money", {"amount": 100}, "unknown_tool"),
    ("send_message", {**ARGS, "channel": "whatsapp"}, "invalid_arguments"),
    ("send_message", {"recipient": "Maria"}, "invalid_arguments"),
])
def test_tool_calls_outside_the_allow_list_or_contract_never_run(tmp_path, name, args, status):
    s = session(tmp_path, policy=replace(settings.load(), confirm_required_tools=frozenset()))
    assert run_call(s, 1, args=args, name=name) == status
    assert run_call(s, 2, args=args, name=name, transcript="yes") == status  # nor after a "yes"
    assert not executed(s) and s.pending_confirmation is None


def test_affirmative_matches_whole_words():
    lexicons = GATEWAY["confirm_words"]
    assert all(isinstance(w, str) for lang in lexicons.values() for ws in lang.values() for w in ws)  # YAML: no bools
    en = lexicons["en"]
    assert affirmative("Yeah, go ahead!", en) and affirmative("OK", en)
    assert not affirmative("yesterday", en) and not affirmative("okay no", en) and not affirmative("", en)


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
    ({"needs_system2": True}, [TTSSpeakFrame, DelegateFrame, LLMFullResponseStartFrame, LLMFullResponseEndFrame]),
])
def test_decision_gate(tmp_path, kw, expected):
    s = session(tmp_path)

    async def go():
        await decide_turn(s, 1, **kw)
        result = await run_test(DecisionGate(s, {"en": "One second."}), frames_to_send=REPLY,
                                expected_down_frames=expected)
        await s.flush()
        return result

    down, _ = asyncio.run(go())
    assert [e["event"] for e in s.events.all()][-1] in ("turn.decided", "turn.delegated")


def test_decision_gate_speaks_the_filler_once_per_turn(tmp_path):
    """A tool round trip re-runs the Talker on the same turn; the filler must not repeat."""
    s = session(tmp_path)

    async def go():
        await decide_turn(s, 1, needs_system2=True)
        down, _ = await run_test(DecisionGate(s, {"en": "One second."}), frames_to_send=REPLY + REPLY)
        await s.flush()
        return down

    down = asyncio.run(go())
    assert [f.text for f in down if isinstance(f, TTSSpeakFrame)] == ["One second."]
    assert [e["event"] for e in s.events.all()].count("turn.delegated") == 1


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

class FakeVllmRealtime:
    """Mirrors vllm/entrypoints/speech_to_text/realtime/connection.py: commit(false) starts one generation that
    consumes queued audio; commit(true) ends it; done carries the text; the queue is cleared afterwards; a failed
    generation sends only `error`. The 'transcript' is the number of audio bytes consumed, so tests count lost audio.
    `fail` lists, per generation number, what goes wrong: "error" or "hang" (never sends done)."""

    def __init__(self, fail: dict[int, str] | None = None):
        self.fail, self.generations, self.connections, self.closed = fail or {}, 0, 0, 0

    async def __call__(self, ws):
        self.connections += 1
        queue: asyncio.Queue = asyncio.Queue()
        state: dict = {"model": None, "gen": None}

        async def generation(n: int):
            consumed = 0
            while (chunk := await queue.get()) is not None:
                consumed += len(chunk)
                await ws.send(json.dumps({"type": "transcription.delta", "delta": "."}))
            await asyncio.sleep(0.05)  # finishing takes a moment, so the user can start talking again meanwhile
            if self.fail.get(n) == "error":
                await ws.send(json.dumps({"type": "error", "error": "generation failed", "code": "processing_error"}))
            elif self.fail.get(n) != "hang":
                await ws.send(json.dumps({"type": "transcription.done", "text": f"bytes={consumed}"}))
            while not queue.empty():
                queue.get_nowait()

        await ws.send(json.dumps({"type": "session.created", "id": "sess-1", "created": 0}))
        try:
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
                        self.generations += 1
                        state["gen"] = asyncio.create_task(generation(self.generations))
        finally:
            self.closed += 1


AUDIO = [InputAudioRawFrame(CHUNK, RATE, 1)]


def utterance(chunks: int) -> list:
    return [VADUserStartedSpeakingFrame()] + AUDIO * chunks + [VADUserStoppedSpeakingFrame()]


def run_stt(frames: list, server: FakeVllmRealtime | None, **kw):
    async def go():
        if server is None:  # nothing listening: ASR is down
            stt = stt_service("ws://127.0.0.1:9", **kw)
            down, _ = await run_test(stt, frames_to_send=frames, pipeline_params=None)
            return down
        async with serve(server, "127.0.0.1", 0) as ws_server:
            stt = stt_service(f"ws://127.0.0.1:{ws_server.sockets[0].getsockname()[1]}", **kw)
            down, _ = await run_test(stt, frames_to_send=frames, pipeline_params=None)
            await asyncio.sleep(0.1)  # let the server see the close
        return down

    return asyncio.run(asyncio.wait_for(go(), 20))


def stt_service(url: str, **kw) -> VllmRealtimeSTTService:
    args = dict(model="voxtral-realtime", preroll_secs=0.5, connect_timeout_secs=1, reconnect_secs=0.2,
                done_timeout_secs=0.5, ttfs_p99_secs=0.5, apology="Sorry, say that again?")
    return VllmRealtimeSTTService(url=url, **{**args, **kw})


def sizes(down: list) -> list[int]:
    return [int(f.text.split("=")[1]) for f in down if isinstance(f, TranscriptionFrame)]


def spoken(down: list) -> list[str]:
    return [f.text for f in down if isinstance(f, TTSSpeakFrame)]


def test_stt_streams_preroll_and_loses_no_audio_when_user_resumes_early():
    frames = (
        [SleepFrame(0.3)]  # the client connects in the background
        + AUDIO * 50                                   # 1 s before speech: only 0.5 s pre-roll is kept
        + [VADUserStartedSpeakingFrame()] + AUDIO * 10
        + [VADUserStoppedSpeakingFrame(), VADUserStartedSpeakingFrame()]  # resumes before done arrives
        + AUDIO * 5 + [VADUserStoppedSpeakingFrame(), SleepFrame(0.5)]
    )
    server = FakeVllmRealtime()
    down = run_stt(frames, server)
    assert sizes(down) == [len(CHUNK) * (25 + 10), len(CHUNK) * 5]
    assert all(f.finalized for f in down if isinstance(f, TranscriptionFrame))  # lets Smart Turn end the turn now
    assert server.closed == server.connections == 1  # the socket is closed when the call ends


@pytest.mark.parametrize("failure", ["error", "hang"])
def test_stt_apologises_and_recovers_after_a_failed_generation(failure):
    frames = ([SleepFrame(0.3)] + utterance(5) + [SleepFrame(0.7)]  # the generation fails or times out
              + AUDIO + [SleepFrame(0.5)]  # live calls send audio every 20 ms; the client reconnects meanwhile
              + AUDIO * 30 + utterance(5) + [SleepFrame(0.5)])
    server = FakeVllmRealtime(fail={1: failure})
    down = run_stt(frames, server)
    assert spoken(down) == ["Sorry, say that again?"]
    assert sizes(down) == [len(CHUNK) * (25 + 5)]  # the next utterance is transcribed on a new connection
    assert server.connections == 2 and server.closed == 2
    assert any(isinstance(f, ErrorFrame) for f in down) is False  # errors go upstream, not to the TTS


def test_stt_apologises_when_the_user_speaks_while_asr_is_down():
    down = run_stt([SleepFrame(0.2)] + utterance(5) + [SleepFrame(0.1)], None)
    assert spoken(down) == ["Sorry, say that again?"]


def test_stt_rejects_audio_that_is_not_16k_mono():
    down = run_stt([InputAudioRawFrame(CHUNK, 8000, 1), SleepFrame(0.1)], None)
    assert not any(isinstance(f, InputAudioRawFrame) and f.sample_rate == 8000 for f in down)
