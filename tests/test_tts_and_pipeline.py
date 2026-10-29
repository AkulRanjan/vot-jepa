import asyncio
import io
import wave

import aiohttp
import numpy as np
from fastapi.testclient import TestClient
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameProcessor

from services.decision.providers.http import HttpDecisionProvider
from services.gateway import bot
from services.tts.server import create_app


def fake_synth(text: str, lang: str) -> tuple[np.ndarray, int]:
    return np.sin(np.linspace(0, 100, 2400)).astype(np.float32), 24_000  # stands in for Chatterbox (unit test)


def test_tts_server_returns_wav_and_only_approved_voices():
    api = TestClient(create_app(synth=fake_synth))
    r = api.post("/tts", json={"text": "Hola", "language": "es-US"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(r.content)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (24_000, 1, 2400)
    assert api.post("/tts", json={"text": "hi", "language": "de"}).status_code == 422


def test_gateway_pipeline_builds_with_pinned_pipecat(tmp_path):
    """Smoke test: every Pipecat class and argument the gateway uses exists in the pinned version."""
    async def build():
        session = await bot.open_session({"user_id": "u-1"}, var_dir=tmp_path)
        assert session.consent is None  # client-supplied ids are ignored until auth exists
        async with aiohttp.ClientSession() as http:
            decider = HttpDecisionProvider("http://127.0.0.1:9")
            p = bot.build_pipeline(session, FrameProcessor(), FrameProcessor(), decider=decider, http=http,
                                   detectors=await bot.turn_detectors(), recording_notice=True)
            await decider.aclose()
            return p

    pipeline = asyncio.run(build())
    assert isinstance(pipeline, Pipeline)
    assert bot.pipeline_params().audio_in_sample_rate == bot.pipeline_params().audio_out_sample_rate == 16_000


def test_fallback_tts_server_serves_only_its_verified_languages():
    from services.tts.server import create_fallback_app

    api = TestClient(create_fallback_app(synth=fake_synth))
    assert api.post("/tts", json={"text": "Hola", "language": "es-US"}).status_code == 200
    assert api.post("/tts", json={"text": "Salut", "language": "fr-FR"}).status_code == 422  # French unverified
