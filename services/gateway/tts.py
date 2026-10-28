"""Pipecat client for services/tts (Chatterbox), modeled on pipecat's PiperHttpTTSService (pinned 1.14.0).
One request per sentence; the base class resamples the 24 kHz reply to the pipeline's 16 kHz."""
from collections.abc import AsyncGenerator

import aiohttp
from pipecat.frames.frames import ErrorFrame, Frame, TTSStoppedFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts


class ChatterboxTTSService(TTSService):
    def __init__(self, *, base_url: str, aiohttp_session: aiohttp.ClientSession, language: str, **kwargs):
        super().__init__(push_start_frame=True, push_stop_frames=True,
                         settings=TTSSettings(model=None, voice=None, language=None), **kwargs)
        self._url, self._http, self._language = base_url.rstrip("/") + "/tts", aiohttp_session, language

    def can_generate_metrics(self) -> bool:
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        try:
            async with self._http.post(self._url, json={"text": text, "language": self._language}) as r:
                if r.status != 200:
                    yield ErrorFrame(error=f"TTS server error {r.status}: {await r.text()}")
                    yield TTSStoppedFrame(context_id=context_id)
                    return
                await self.start_tts_usage_metrics(text)
                async for frame in self._stream_audio_frames_from_iterator(
                    r.content.iter_chunked(self.chunk_size), strip_wav_header=True, context_id=context_id
                ):
                    await self.stop_ttfb_metrics()
                    yield frame
        except Exception as e:
            yield ErrorFrame(error=f"TTS request failed: {e}")
        finally:
            await self.stop_ttfb_metrics()
