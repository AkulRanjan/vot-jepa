"""The gateway's TTS client against stand-in TTS servers (unit tests; tests/integration runs the real models)."""
import asyncio
import io
import wave

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import SleepFrame, run_test

from services.gateway.tts import HttpTTSService, TTSFailed, check_wav_header


def wav(rate=24_000, channels=1, width=2, n=2400) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(np.zeros(n * channels, dtype=f"<i{width}").tobytes())
    return buf.getvalue()


def server(behaviour: str, hits: list[str]):
    async def tts(request: web.Request) -> web.Response:
        hits.append((await request.json())["text"])
        if behaviour == "error":
            return web.Response(status=422, text="echoes the sentence")
        if behaviour == "slow":
            await asyncio.sleep(1.0)
        if behaviour == "stereo":
            return web.Response(body=wav(channels=2), content_type="audio/wav")
        return web.Response(body=wav(), content_type="audio/wav")

    app = web.Application()
    app.router.add_post("/tts", tts)
    return app


async def speak(primary: str, fallback: str | None, sentences: list[str]):
    hits: dict[str, list[str]] = {"primary": [], "fallback": []}
    switched: list[str] = []
    runners: list[web.AppRunner] = []
    urls: list[str | None] = []
    for name, behaviour in (("primary", primary), ("fallback", fallback)):
        if behaviour is None:
            urls.append(None)
            continue
        runner = web.AppRunner(server(behaviour, hits[name]))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        runners.append(runner)
        urls.append(f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}")  # type: ignore[union-attr]
    try:
        async with aiohttp.ClientSession() as http:
            tts = HttpTTSService(base_url=str(urls[0]), fallback_url=urls[1], aiohttp_session=http, language="en-US",
                                 timeout_secs=0.3, on_fallback=switched.append)
            frames = [f for s in sentences for f in (TTSSpeakFrame(s), SleepFrame(0.6))]
            down, up = await run_test(tts, frames_to_send=frames,
                                      pipeline_params=PipelineParams(audio_out_sample_rate=16_000))
    finally:
        for r in runners:
            await r.cleanup()
    return down, up, hits, switched


def audio(frames) -> list[TTSAudioRawFrame]:
    return [f for f in frames if isinstance(f, TTSAudioRawFrame)]


def errors(down, up) -> list[str]:
    return [f.error for f in [*down, *up] if isinstance(f, ErrorFrame)]


def test_speaks_from_the_primary_resampled_to_16k():
    down, up, hits, switched = asyncio.run(speak("ok", "ok", ["Hello there."]))
    assert audio(down) and {(f.sample_rate, f.num_channels) for f in audio(down)} == {(16_000, 1)}
    assert hits == {"primary": ["Hello there."], "fallback": []} and switched == []


@pytest.mark.parametrize("failure", ["error", "slow"])
def test_switches_to_the_fallback_voice_for_the_rest_of_the_call(failure):
    down, up, hits, switched = asyncio.run(speak(failure, "ok", ["First.", "Second."]))
    assert audio(down)
    assert hits == {"primary": ["First."], "fallback": ["First.", "Second."]}
    assert len(switched) == 1
    assert not any("echoes the sentence" in e for e in errors(down, up))  # a server body never reaches logs


def test_reports_an_error_when_both_voices_fail():
    down, up, hits, switched = asyncio.run(speak("error", "error", ["Hello."]))
    assert not audio(down) and any("TTS failed" in e for e in errors(down, up))


def test_rejects_audio_that_is_not_mono_16_bit():
    down, up, hits, switched = asyncio.run(speak("stereo", None, ["Hello."]))
    assert not audio(down) and any("2 channels" in e for e in errors(down, up))


def test_wav_header_check():
    assert check_wav_header(wav()[:44]) == 24_000
    with pytest.raises(TTSFailed):
        check_wav_header(wav(width=4)[:44])
    with pytest.raises(TTSFailed):
        check_wav_header(b"RIFF" + b"\x00" * 40)


def test_sentences_failing_at_once_switch_voices_once(monkeypatch):
    """Pipecat synthesises sentences concurrently: two primary failures must not skip past the fallback."""
    switched: list[str] = []

    async def go():
        async with aiohttp.ClientSession() as http:
            tts = HttpTTSService(base_url="http://primary", fallback_url="http://fallback", aiohttp_session=http,
                                 language="en-US", timeout_secs=1, on_fallback=switched.append)

            async def fake_speak(url, text, context_id):
                await asyncio.sleep(0.05)  # both sentences are in flight before either fails
                if "primary" in url:
                    raise TTSFailed("down")
                yield TTSAudioRawFrame(b"\x00\x00", 16_000, 1)

            monkeypatch.setattr(tts, "_speak", fake_speak)

            async def drain(text):
                return [f async for f in tts.run_tts(text, text)]

            return await asyncio.gather(drain("one"), drain("two"), drain("three"))

    results = asyncio.run(go())
    assert all(any(isinstance(f, TTSAudioRawFrame) for f in r) for r in results)
    assert len(switched) == 1
