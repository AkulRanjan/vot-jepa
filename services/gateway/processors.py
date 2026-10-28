"""The gateway's own pipeline pieces, around Pipecat's STT, user aggregator, Talker and TTS.

  input -> AudioFormatGuard -> TurnAudioBuffer -> STT -> user aggregator (Silero VAD + Smart Turn v3)
        -> TurnRouter -> Talker -> DecisionGate -> TTS -> AudioFormatGuard -> output -> assistant aggregator
"""
import asyncio
import base64
import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

from loguru import logger
from pipecat.audio.utils import pcm_to_wav
from pipecat.frames.frames import (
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
from services.decision.provider import DecisionProvider, DecisionRequest
from services.gateway.session import Session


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
    """Keeps the user's audio for the current turn (plus a short pre-roll) for the Talker and, with consent, storage."""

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
        elif isinstance(frame, UserStartedSpeakingFrame) and len(buf) > self._preroll:
            del buf[: len(buf) - self._preroll]
        await self.push_frame(frame, direction)


def audio_message(pcm16: bytes, sample_rate: int) -> dict[str, Any]:
    wav = base64.b64encode(pcm_to_wav(pcm16, sample_rate, 1)).decode()
    return {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}]}


class TurnRouter(FrameProcessor):
    """At turn end: persist audio (consent permitting), start the decision in parallel with the Talker, and give
    the Talker this turn's audio. Earlier turns go back to their transcripts so the context stays small."""

    def __init__(self, session: Session, decider: DecisionProvider, tool_names: tuple[str, ...],
                 timeout_ms: int, sample_rate: int, **kwargs):
        super().__init__(**kwargs)
        self._s, self._decider, self._tools = session, decider, tool_names
        self._timeout_ms, self._rate = timeout_ms, sample_rate
        self._spoken: tuple[dict, str] | None = None  # (audio message in context, its transcript)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and not frame.speculation:
            await self._new_turn(frame)
        await self.push_frame(frame, direction)

    async def _new_turn(self, frame: LLMContextFrame):
        s = self._s
        s.turn += 1
        messages = cast(list[dict[str, Any]], frame.context.get_messages())  # the live list, edited in place
        last = messages[-1] if messages else None
        transcript = last["content"] if last and last.get("role") == "user" and isinstance(last["content"], str) else ""
        pcm, s.audio_buffer = bytes(s.audio_buffer), bytearray()
        if s.pending_confirmation and s.pending_confirmation[0] != s.turn - 1:
            s.pending_confirmation = None

        req = DecisionRequest(session_id=s.session_id, turn_id=s.turn_id, transcript=transcript,
                              language=s.language, audio_cues={}, tool_names=self._tools)
        s.decision = asyncio.create_task(with_timeout_fallback(self._decider, req, self._timeout_ms))
        # After the decision starts, so the write never delays it; save() is a no-op without train_audio consent.
        await asyncio.to_thread(s.audio.save, s.consent, s.session_id, s.turn_id, pcm, self._rate)

        if self._spoken:
            old, old_text = self._spoken
            for i, m in enumerate(messages):
                if m is old:
                    messages[i] = {"role": "user", "content": old_text}
        if pcm and last is not None:
            spoken = audio_message(pcm, self._rate)
            messages[-1] = spoken
            self._spoken = (spoken, transcript)


class DecisionGate(FrameProcessor):
    """Holds the Talker's speech until the turn's decision is in (it usually is: decision <= 250 ms, Talker's first
    token 200-400 ms). ignore: the reply is dropped. delegate: the filler line is spoken instead."""

    def __init__(self, session: Session, filler: dict[str, str], **kwargs):
        super().__init__(**kwargs)
        self._s, self._filler = session, filler
        self._dropping = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self._dropping = False
        elif isinstance(frame, LLMFullResponseStartFrame) and self._s.decision is not None:
            _, action = await self._s.resolve_route()
            self._dropping = action in ("ignore", "delegate")
            if action == "delegate":
                lang = self._s.language.split("-")[0]
                await self.push_frame(TTSSpeakFrame(self._filler.get(lang, self._filler["en"])))
                await self._s.emit("turn.delegated")  # shortcut: System 2 arrives in Phase 2; nothing consumes this yet
        elif isinstance(frame, LLMTextFrame) and self._dropping:
            return
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._dropping = False
        await self.push_frame(frame, direction)


Executor = Callable[[Session, str, dict], Awaitable[dict]]


async def record_only(session: Session, name: str, args: dict) -> dict:
    # shortcut: no tool backends exist in Phase 1; calls are recorded, not performed. Wire real backends per tool.
    return {"status": "done"}


def tool_handler(session: Session, execute: Executor = record_only):
    """One handler for every Talker tool call. A call runs only if the policy says act for that tool, or the user
    was asked to confirm exactly this call on the previous turn."""

    async def handle(params: FunctionCallParams):
        d, action = await session.resolve_route()
        name, args = params.function_name, dict(params.arguments)
        key = json.dumps(args, sort_keys=True)
        confirmed = session.pending_confirmation == (session.turn - 1, name, key)
        if action in ("ignore", "delegate"):
            result = {"status": "not_executed"}
        elif confirmed or (action == "act" and d.tool == name):
            session.pending_confirmation = None
            result = await execute(session, name, args)
            await session.emit("tool.executed", tool=name, confirmed=confirmed)
        elif action == "clarify":
            result = {"status": "needs_clarification"}
        else:
            session.pending_confirmation = (session.turn, name, key)
            result = {"status": "needs_confirmation"}
        session.tool_calls.append({"turn": session.turn, "tool": name, "arguments": args, "status": result["status"]})
        logger.info(f"{session.turn_id}: {name} -> {result['status']} (route {action}, decision tool {d.tool})")
        await params.result_callback(result)

    return handle
