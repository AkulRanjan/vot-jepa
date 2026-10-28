"""Streaming ASR: Voxtral Realtime served by vLLM's /v1/realtime WebSocket.

Pipecat's MistralSTTService cannot be pointed at vLLM: the mistralai SDK speaks a different path and event names
(/v1/audio/transcriptions/realtime, transcription.text.delta). Protocol confirmed in the vLLM 0.31.0 source
(vllm/entrypoints/speech_to_text/realtime/{protocol,connection}.py):
  - send session.update{model} once; input_audio_buffer.append{audio: base64 PCM16 @ 16 kHz};
  - commit{final: false} starts ONE streaming generation that consumes audio as it arrives;
  - commit{final: true} ends it -> transcription.delta* then transcription.done{text}; the server then clears its queue.
So audio is held locally while no generation runs (a pre-roll when idle, everything while one is finishing).
"""
import base64
import json
import time
from collections.abc import AsyncGenerator

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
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


class VllmRealtimeSTTService(STTService):
    def __init__(self, *, url: str, model: str, preroll_secs: float, connect_timeout_secs: float,
                 reconnect_secs: float, apology: str | None = None, **kwargs):
        super().__init__(sample_rate=SAMPLE_RATE, settings=STTSettings(model=model, language=None), **kwargs)
        self._url, self._model, self._apology = url, model, apology
        self._connect_timeout, self._reconnect_secs = connect_timeout_secs, reconnect_secs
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

    async def _connect(self):
        try:
            self._ws = await connect(self._url, open_timeout=self._connect_timeout)
            created = json.loads(await self._ws.recv())
            if created.get("type") != "session.created":
                raise RuntimeError(f"expected session.created, got {created}")
            await self._send({"type": "session.update", "model": self._model})
            self._state, self._restart, self._text = "idle", None, ""
            self._receive_task = self.create_task(self._receive(), name="vllm_stt_receive")
        except Exception as e:
            self._ws = None
            await self.push_error(error_msg=f"Error connecting to vLLM realtime ASR: {e}", exception=e)

    async def _disconnect(self):
        if self._connect_task:
            await self.cancel_task(self._connect_task)
            self._connect_task = None
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        if self._ws:
            try:
                await self._ws.close()
            finally:
                self._ws = None

    async def _send(self, event: dict):
        assert self._ws is not None
        await self._ws.send(json.dumps(event))

    async def _append(self, pcm: bytes):
        if pcm:
            await self._send({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})

    async def _begin(self):  # not _start: AIService._start(frame) is a lifecycle hook
        ended, self._restart = self._restart == "ended", None
        await self._send({"type": "input_audio_buffer.commit", "final": False})
        self._state = "streaming"
        held, self._held = bytes(self._held), bytearray()
        await self._append(held)
        if ended:
            await self._finish()

    async def _finish(self):
        await self._send({"type": "input_audio_buffer.commit", "final": True})
        self._state = "finishing"

    async def process_frame(self, frame: Frame, direction: FrameDirection):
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
        if self._ws and self._state == "streaming":
            await self._append(audio)
        else:
            self._held.extend(audio)
            if self._state == "idle" and len(self._held) > self._preroll_bytes:
                del self._held[: len(self._held) - self._preroll_bytes]
        yield None

    async def _receive(self):
        assert self._ws is not None
        try:
            async for message in self._ws:
                event = json.loads(message)
                kind = event.get("type")
                if kind == "transcription.delta":
                    self._text += event["delta"]
                    await self.push_frame(InterimTranscriptionFrame(self._text, self._user_id, time_now_iso8601()))
                elif kind == "transcription.done":
                    if text := event["text"].strip():
                        await self.push_frame(TranscriptionFrame(text, self._user_id, time_now_iso8601()))
                    self._state, self._text = "idle", ""
                    if self._restart:
                        await self._begin()
                elif kind == "error":
                    await self.push_error(error_msg=f"vLLM realtime ASR error: {event.get('error')}")
                else:
                    logger.debug(f"{self}: ignoring realtime event {kind}")
        except Exception as e:
            await self.push_error(error_msg=f"vLLM realtime ASR receive error: {e}", exception=e)
        finally:
            self._ws = None
