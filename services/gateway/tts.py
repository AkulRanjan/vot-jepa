"""Pipecat client for services/tts, modeled on pipecat's PiperHttpTTSService (pinned 1.14.0). One request per
sentence; the base class resamples the server's reply (Chatterbox: 24 kHz) to the pipeline's 16 kHz.

Failure behaviour (playbook connection map): a sentence that fails before any audio is retried on the fallback TTS
server (VoxCPM2), and the call stays on the fallback voice from then on."""
import asyncio
import struct
from collections.abc import AsyncGenerator, AsyncIterator, Callable

import aiohttp
from pipecat.frames.frames import ErrorFrame, Frame, TTSStoppedFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts

WAV_HEADER = 44  # what both our TTS servers write (stdlib wave), and what pipecat strips


class TTSFailed(Exception):
    pass


def check_wav_header(header: bytes) -> int:
    """The reply's sample rate, after checking it is mono 16-bit PCM: pipecat assumes that and only reads the rate."""
    if len(header) != WAV_HEADER or header[:4] != b"RIFF" or header[8:16] != b"WAVEfmt " or header[36:40] != b"data":
        raise TTSFailed("not a canonical WAV header")
    fmt, channels, rate = struct.unpack("<HHI", header[20:28])
    (bits,) = struct.unpack("<H", header[34:36])
    if (fmt, channels, bits) != (1, 1, 16):
        raise TTSFailed(f"TTS audio is format {fmt}, {channels} channels, {bits}-bit; need PCM mono 16-bit")
    return rate


class HttpTTSService(TTSService):
    def __init__(self, *, base_url: str, fallback_url: str | None, aiohttp_session: aiohttp.ClientSession,
                 language: str, timeout_secs: float, on_fallback: Callable[[str], None] | None = None, **kwargs):
        super().__init__(push_start_frame=True, push_stop_frames=True,
                         settings=TTSSettings(model=None, voice=None, language=None), **kwargs)
        self._urls = [u.rstrip("/") + "/tts" for u in (base_url, fallback_url) if u]
        self._active, self._http, self._language = 0, aiohttp_session, language
        self._timeout = aiohttp.ClientTimeout(total=timeout_secs)
        self._on_fallback = on_fallback

    def can_generate_metrics(self) -> bool:
        return True

    async def _speak(self, url: str, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        async with self._http.post(url, json={"text": text, "language": self._language}, timeout=self._timeout) as r:
            if r.status != 200:
                raise TTSFailed(f"HTTP {r.status}")  # never the body: a 422 echoes the sentence
            header = await r.content.readexactly(WAV_HEADER)
            check_wav_header(header)
            await self.start_tts_usage_metrics(text)

            async def chunks() -> AsyncIterator[bytes]:
                yield header
                async for chunk in r.content.iter_chunked(self.chunk_size):
                    yield chunk

            async for frame in self._stream_audio_frames_from_iterator(
                chunks(), strip_wav_header=True, context_id=context_id
            ):
                await self.stop_ttfb_metrics()
                yield frame

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        started = False
        voice = self._active
        try:
            while True:
                try:
                    async for frame in self._speak(self._urls[voice], text, context_id):
                        started = True
                        yield frame
                    return
                except (aiohttp.ClientError, TimeoutError, asyncio.IncompleteReadError, TTSFailed) as e:
                    why = f"{type(e).__name__}: {e}" if isinstance(e, TTSFailed) else type(e).__name__
                    if voice + 1 >= len(self._urls):
                        yield ErrorFrame(error=f"TTS failed ({why})")
                        yield TTSStoppedFrame(context_id=context_id)
                        return
                    voice += 1
                    # Sentences can fail at once: only the first switch counts, and the index never passes the end.
                    if self._active < voice:
                        self._active = voice  # the rest of the call uses the fallback voice
                        if self._on_fallback:
                            self._on_fallback(why)
                    if started:  # audio already played: retrying would repeat the start of the sentence
                        # Say so: the gateway retries its own utterances when a sentence was cut short.
                        yield ErrorFrame(error=f"TTS cut a sentence short ({why})")
                        return
        finally:
            await self.stop_ttfb_metrics()
