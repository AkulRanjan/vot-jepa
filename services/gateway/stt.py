"""Streaming ASR: Voxtral Realtime served by vLLM's /v1/realtime WebSocket.

Pipecat's MistralSTTService cannot be pointed at vLLM: the mistralai SDK speaks a different path and event names
(/v1/audio/transcriptions/realtime, transcription.text.delta). Protocol confirmed in the vLLM 0.31.0 source
(vllm/entrypoints/speech_to_text/realtime/{protocol,connection}.py):
  - send session.update{model} once; input_audio_buffer.append{audio: base64 PCM16 @ 16 kHz};
  - commit{final: false} starts ONE streaming generation that consumes audio as it arrives;
  - commit{final: true} ends it -> transcription.delta* then transcription.done{text}; the server then clears its queue.
So audio is held locally while no generation runs (a pre-roll when idle, everything while one is finishing).
"""
import asyncio
import base64
import json
import time
from collections.abc import AsyncGenerator

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601
from websockets.asyncio.client import ClientConnection, connect

SAMPLE_RATE = 16_000  # the vLLM endpoint only accepts 16 kHz PCM16
START = {"type": "input_audio_buffer.commit", "final": False}
FINAL = {"type": "input_audio_buffer.commit", "final": True}


def append(pcm: bytes) -> dict:
    return {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}


class VllmRealtimeSTTService(STTService):
    def __init__(self, *, url: str, model: str, preroll_secs: float, connect_timeout_secs: float,
                 reconnect_secs: float, done_timeout_secs: float, ttfs_p99_secs: float, apology: str | None = None,
                 **kwargs):
        super().__init__(sample_rate=SAMPLE_RATE, settings=STTSettings(model=model, language=None),
                         ttfs_p99_latency=ttfs_p99_secs, **kwargs)
        self._url, self._model, self._apology = url, model, apology
        self._connect_timeout, self._reconnect_secs = connect_timeout_secs, reconnect_secs
        self._done_timeout, self._done_deadline = done_timeout_secs, float("inf")
        self._send_lock = asyncio.Lock()  # one ordered event stream: audio, VAD and receive tasks all send
        self._connect_task = None
        self._last_attempt = float("-inf")
        self._missed = False  # the user spoke while ASR was down
        self._preroll_bytes = int(preroll_secs * SAMPLE_RATE) * 2
        self._ws: ClientConnection | None = None
        self._receive_task = None
        self._state = "idle"  # idle | streaming | finishing
        # The user spoke again while the previous generation was finishing: None, "speaking", or "ended"
        # (that utterance also finished before we could start it).
        self._restart: str | None = None
        self._held = bytearray()
        self._text = ""

    def can_generate_metrics(self) -> bool:
        return True

    async def setup(self, setup: FrameProcessorSetup):  # type: ignore[override]  # same as pipecat's MistralSTTService
        await super().setup(setup)
        assert self.sample_rate == SAMPLE_RATE, f"vLLM realtime needs {SAMPLE_RATE} Hz, got {self.sample_rate}"
        self._reconnect_soon()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        await super().cleanup()
        await self._disconnect()

    def _reconnect_soon(self):
        """Connect in the background, at most once per reconnect_secs: never on the audio path."""
        busy = self._connect_task is not None and not self._connect_task.done()
        if not busy and time.monotonic() - self._last_attempt >= self._reconnect_secs:
            self._last_attempt = time.monotonic()
            self._connect_task = self.create_task(self._connect(), name="vllm_stt_connect")

    def _reset(self):
        self._state, self._restart, self._text, self._done_deadline = "idle", None, "", float("inf")
        del self._held[: max(0, len(self._held) - self._preroll_bytes)]

    async def _connect(self):
        ws = None
        try:
            ws = await connect(self._url, open_timeout=self._connect_timeout)
            created = json.loads(await asyncio.wait_for(ws.recv(), self._connect_timeout))
            if created.get("type") != "session.created":
                raise RuntimeError(f"expected session.created, got {created.get('type')}")
            await ws.send(json.dumps({"type": "session.update", "model": self._model}))
            self._ws = ws
            self._reset()
            self._receive_task = self.create_task(self._receive(ws), name="vllm_stt_receive")
        except Exception as e:
            if ws is not None:
                await ws.close()
            await self.push_error(error_msg=f"Error connecting to vLLM realtime ASR: {type(e).__name__}", exception=e)

    async def _disconnect(self):
        ws, self._ws = self._ws, None  # cleared first: the receive task's finally must not race the close
        for task in (self._connect_task, self._receive_task):
            if task:
                await self.cancel_task(task)
        self._connect_task = self._receive_task = None
        if ws is not None:
            await ws.close()

    async def _fail(self, why: str):
        """A generation failed or never finished: tell the user, drop the connection and reconnect."""
        utterance_lost = self._state != "idle" or self._restart is not None
        await self.push_error(error_msg=f"vLLM realtime ASR: {why}")
        ws, self._ws = self._ws, None
        self._reset()
        if ws is not None:
            await ws.close()
        self._last_attempt = float("-inf")
        self._reconnect_soon()
        if utterance_lost and self._apology:
            await self.push_frame(TTSSpeakFrame(self._apology))

    async def _send(self, *events: dict):
        async with self._send_lock:
            if self._ws is None:
                return
            for event in events:
                await self._ws.send(json.dumps(event))

    async def _begin(self):  # not _start: AIService._start(frame) is a lifecycle hook
        # State changes before any await, so VAD frames handled meanwhile see the new state.
        ended, self._restart = self._restart == "ended", None
        held, self._held = bytes(self._held), bytearray()
        self._state = "finishing" if ended else "streaming"
        if ended:
            self._done_deadline = time.monotonic() + self._done_timeout
        await self._send(START, *([append(held)] if held else []), *([FINAL] if ended else []))

    async def _finish(self):
        self._state, self._done_deadline = "finishing", time.monotonic() + self._done_timeout
        await self._send(FINAL)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, InputAudioRawFrame) and (frame.sample_rate, frame.num_channels) != (SAMPLE_RATE, 1):
            await self.push_error(error_msg=f"ASR input: got {frame.sample_rate} Hz x{frame.num_channels}")
            return
        await super().process_frame(frame, direction)
        if not self._ws:
            if isinstance(frame, VADUserStartedSpeakingFrame):
                self._missed = True
            elif isinstance(frame, VADUserStoppedSpeakingFrame) and self._missed:
                self._missed = False
                if self._apology:  # ASR is down: say so and ask the user to repeat, rather than go silent
                    await self.push_frame(TTSSpeakFrame(self._apology))
            return
        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._state == "idle":
                await self._begin()
            elif self._state == "finishing":
                self._restart = "speaking"
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._state == "streaming":
                await self._finish()
            elif self._restart == "speaking":
                self._restart = "ended"

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if not self._ws:
            self._reconnect_soon()
        elif time.monotonic() > self._done_deadline:
            await self._fail("no transcription.done before the timeout")
        if self._ws and self._state == "streaming":
            await self._send(append(audio))
        else:
            self._held.extend(audio)
            if self._state == "idle" and len(self._held) > self._preroll_bytes:
                del self._held[: len(self._held) - self._preroll_bytes]
        yield None

    async def _receive(self, ws: ClientConnection):
        try:
            async for message in ws:
                event = json.loads(message)
                kind = event.get("type")
                if kind == "transcription.delta":
                    self._text += event["delta"]
                    await self.push_frame(InterimTranscriptionFrame(self._text, self._user_id, time_now_iso8601()))
                elif kind == "transcription.done":
                    if text := event["text"].strip():
                        # finalized: Smart Turn can end the turn now instead of waiting out the STT p99 budget.
                        await self.push_frame(TranscriptionFrame(text, self._user_id, time_now_iso8601(),
                                                                 finalized=True))
                    restart = self._restart
                    self._state, self._text, self._done_deadline = "idle", "", float("inf")
                    if restart:
                        await self._begin()
                elif kind == "error":
                    # vLLM sends no transcription.done after a failed generation (realtime/connection.py).
                    await self._fail(f"server error {event.get('code') or 'unknown'}")
                    return
                else:
                    logger.debug(f"{self}: ignoring realtime event {kind}")
        except Exception as e:
            await self.push_error(error_msg=f"vLLM realtime ASR receive error: {type(e).__name__}", exception=e)
        finally:
            if self._ws is ws:
                self._ws = None
                self._reset()
