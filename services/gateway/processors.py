"""The gateway's own pipeline pieces, around Pipecat's STT, user aggregator, Talker and TTS.

  input -> AudioFormatGuard -> TurnAudioBuffer -> STT -> user aggregator (Silero VAD + Smart Turn v3)
        -> TurnRouter -> Talker -> DecisionGate -> TTS -> AudioFormatGuard -> output -> assistant aggregator
"""
import asyncio
import base64
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any, cast

from jsonschema import Draft202012Validator
from loguru import logger
from pipecat.audio.utils import pcm_to_wav
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    EndWorkerFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams

from services.decision.fallback import with_timeout_fallback
from services.decision.provider import Decision, DecisionProvider, DecisionRequest
from services.decision.settings import tool_contracts
from services.gateway.session import Session
from services.gateway.system2 import DelegateFrame

INAUDIBLE = "(inaudible)"  # stands in for a turn with no transcript; an empty user message is a 400 for the Talker


class AudioFormatGuard(FrameProcessor):
    """Fails the call loudly if audio at this boundary is not the gateway's format (16 kHz mono)."""

    def __init__(self, sample_rate: int, boundary: str, **kwargs):
        super().__init__(**kwargs)
        self._rate, self._boundary = sample_rate, boundary

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame | OutputAudioRawFrame) and (
            frame.sample_rate != self._rate or frame.num_channels != 1
        ):
            why = f"{self._boundary}: got {frame.sample_rate} Hz x{frame.num_channels}, need {self._rate} Hz mono"
            await self.push_error(why)
            await self.push_frame(EndWorkerFrame(reason=why))  # a call with the wrong audio format is ended
            return
        await self.push_frame(frame, direction)


class TurnAudioBuffer(FrameProcessor):
    """Keeps the user's audio for the current turn (plus a short pre-roll) for the Talker and, with consent, storage.
    Also notes when the bot's first speech (the recording notice) has finished: no audio is kept before that."""

    def __init__(self, session: Session, sample_rate: int, preroll_secs: float, max_secs: float, **kwargs):
        super().__init__(**kwargs)
        self._s = session
        self._preroll = int(preroll_secs * sample_rate) * 2
        self._max = int(max_secs * sample_rate) * 2

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        buf = self._s.audio_buffer
        if isinstance(frame, InputAudioRawFrame):
            buf.extend(frame.audio)
            if len(buf) > self._max:
                del buf[: len(buf) - self._max]
        elif isinstance(frame, UserStartedSpeakingFrame):
            # Decided at the turn's start: speech that began during the notice is never kept, even if the turn
            # ends after it (the mute can be released early by an error).
            self._s.turn_recordable = self._s.notice_done
            if len(buf) > self._preroll:
                del buf[: len(buf) - self._preroll]
        elif isinstance(frame, BotStoppedSpeakingFrame) and not self._s.notice_done:
            self._s.notice_done = True  # the user was muted until now (MuteUntilFirstBotComplete)
        await self.push_frame(frame, direction)


def audio_message(pcm16: bytes, sample_rate: int) -> dict[str, Any]:
    wav = base64.b64encode(pcm_to_wav(pcm16, sample_rate, 1)).decode()
    return {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}]}


async def timed_decision(decider: DecisionProvider, req: DecisionRequest, timeout_ms: int) -> Decision:
    """The decision as the gateway saw it: latency_ms is the whole round trip, HTTP included."""
    t0 = time.perf_counter()
    d = await with_timeout_fallback(decider, req, timeout_ms)
    return replace(d, latency_ms=(time.perf_counter() - t0) * 1000)


class TurnRouter(FrameProcessor):
    """At turn end: start the decision in parallel with the Talker, give the Talker this turn's audio, and persist
    the audio afterwards (consent permitting). Earlier turns go back to their transcripts so the context stays small.
    """

    def __init__(self, session: Session, decider: DecisionProvider, tool_names: tuple[str, ...],
                 timeout_ms: int, sample_rate: int, **kwargs):
        super().__init__(**kwargs)
        self._s, self._decider, self._tools = session, decider, tool_names
        self._timeout_ms, self._rate = timeout_ms, sample_rate
        self._spoken: tuple[dict, str] | None = None  # (audio message in context, its transcript)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and not frame.speculation:
            recordable, self._s.turn_recordable = self._s.turn_recordable, False
            pcm = self._new_turn(frame)
            await self.push_frame(frame, direction)
            if pcm and recordable:  # after the push: a disk write must never delay the Talker
                self._s.background(self._save(self._s.turn_id, pcm))
            return
        await self.push_frame(frame, direction)

    def _new_turn(self, frame: LLMContextFrame) -> bytes:
        s = self._s
        s.turn += 1
        messages = cast(list[dict[str, Any]], frame.context.get_messages())  # the live list, edited in place
        last = messages[-1] if messages and messages[-1].get("role") == "user" else None
        # A context frame without a new user message (e.g. Pipecat's empty-turn recovery prompt) is no user turn.
        s.transcript = last["content"] if last is not None and isinstance(last["content"], str) else ""
        pcm, s.audio_buffer = bytes(s.audio_buffer), bytearray()
        if s.pending_confirmation and s.pending_confirmation[0] != s.turn - 1:
            s.pending_confirmation = None

        req = DecisionRequest(session_id=s.session_id, turn_id=s.turn_id, transcript=s.transcript,
                              language=s.language, audio_cues={}, tool_names=self._tools)
        s.decision = asyncio.create_task(timed_decision(self._decider, req, self._timeout_ms))

        if self._spoken:
            old, old_text = self._spoken
            for i, m in enumerate(messages):
                if m is old:
                    messages[i] = {"role": "user", "content": old_text or INAUDIBLE}
            self._spoken = None
        if pcm and last is not None:
            spoken = audio_message(pcm, self._rate)
            messages[-1] = spoken
            self._spoken = (spoken, s.transcript)
        return pcm

    async def _save(self, turn_id: str, pcm: bytes):
        """Keeps a turn's audio only after the recording notice played, and only while the consent still allows it
        (re-read, so a revocation or deletion during the call stops recording at the next turn)."""
        s = self._s
        if s.consent is None or not s.consent.train_audio:
            return
        if s.consent_source is not None:
            s.consent = await s.consent_source(s.consent.user_id)
        await asyncio.to_thread(s.audio.save, s.consent, s.session_id, turn_id, pcm, self._rate)


class DecisionGate(FrameProcessor):
    """Holds the Talker's speech until the turn's decision is in (it usually is: decision <= 250 ms, Talker's first
    token 200-400 ms). ignore: the reply is dropped. delegate: the filler line is spoken instead, once per turn."""

    def __init__(self, session: Session, filler: dict[str, str], **kwargs):
        super().__init__(**kwargs)
        self._s, self._filler = session, filler
        self._dropping = False
        self._delegated_turn = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self._dropping = False
        elif isinstance(frame, LLMFullResponseStartFrame) and self._s.decision is not None:
            _, action = await self._s.resolve_route()
            self._dropping = action in ("ignore", "delegate")
            if action == "delegate" and self._delegated_turn != self._s.turn:  # a tool round trip re-runs the Talker
                self._delegated_turn = self._s.turn
                lang = self._s.language.split("-")[0]
                await self.push_frame(TTSSpeakFrame(self._filler.get(lang, self._filler["en"])))
                await self.push_frame(DelegateFrame(goal=self._s.transcript))  # to System2Bridge
                self._s.emit_soon("turn.delegated")
        elif isinstance(frame, LLMTextFrame) and self._dropping:
            return
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._dropping = False
        await self.push_frame(frame, direction)


def words(text: str) -> str:
    return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "


def affirmative(transcript: str, lexicon: dict[str, list[str]]) -> bool:
    """An explicit yes with no no in it. Deliberately strict: a miss only means the Talker asks again."""
    said = words(transcript)

    def has(phrases: list[str]) -> bool:
        return any(words(p) in said for p in phrases)

    return has(lexicon["accept"]) and not has(lexicon["reject"])


Executor = Callable[[Session, str, dict], Awaitable[dict]]


async def record_only(session: Session, name: str, args: dict) -> dict:
    # shortcut: no tool backends exist in Phase 1; calls are recorded, not performed. Wire real backends per tool.
    return {"status": "done"}


def tool_handler(session: Session, allowed: tuple[str, ...], confirm_words: dict[str, dict[str, list[str]]],
                 execute: Executor = record_only):
    """One handler for every Talker tool call. A call runs only if it is allow-listed and valid against its contract,
    and either the policy says act for that tool, or the user explicitly said yes to exactly this call on the
    previous turn."""
    validators = {name: Draft202012Validator(c) for name, c in tool_contracts().items() if name in allowed}

    async def handle(params: FunctionCallParams):
        d, action = await session.resolve_route()
        name, args = params.function_name, dict(params.arguments)
        key = json.dumps(args, sort_keys=True)
        lexicon = confirm_words.get(session.language.split("-")[0], confirm_words["en"])
        confirmed = (session.pending_confirmation == (session.turn - 1, name, key)
                     and affirmative(session.transcript, lexicon))
        result: dict[str, Any]
        if name not in validators:
            result = {"status": "unknown_tool"}
        elif errors := sorted(e.message for e in validators[name].iter_errors(args)):
            result = {"status": "invalid_arguments", "errors": errors}
        elif action in ("ignore", "delegate"):
            result = {"status": "not_executed"}
        elif confirmed or (action == "act" and d.tool == name):
            session.pending_confirmation = None
            result = await execute(session, name, args)
            session.emit_soon("tool.executed", tool=name, confirmed=confirmed)
        elif action == "clarify":
            result = {"status": "needs_clarification"}
        else:
            session.pending_confirmation = (session.turn, name, key)
            result = {"status": "needs_confirmation"}
        session.tool_calls.append({"turn": session.turn, "tool": name, "arguments": args, "status": result["status"]})
        logger.info(f"{session.turn_id}: tool call -> {result['status']} (route {action})")
        await params.result_callback(result)

    return handle
