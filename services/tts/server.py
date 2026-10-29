"""TTS servers: Chatterbox Multilingual (primary) and VoxCPM2 (fallback voice) behind the same HTTP API, one
sentence per request (the gateway sends sentences as the Talker produces them). Run on the GPU box:

    uvicorn --factory services.tts.server:create_app --port 8020            # requirements-tts.txt
    uvicorn --factory services.tts.server:create_fallback_app --port 8021   # requirements-tts-fallback.txt
"""
import asyncio
import io
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["tts"]
Synth = Callable[[str, str], tuple[np.ndarray, int]]


class SpeakIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    language: str = Field(pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")


def to_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def load_chatterbox(cfg: dict[str, Any]) -> Synth:
    # Imported here: torch and chatterbox exist only on the GPU box, not in the dev venv.
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    ckpt = snapshot_download(cfg["repo_id"], revision=cfg["revision"], allow_patterns=cfg["files"])
    model = ChatterboxMultilingualTTS.from_local(Path(ckpt), cfg["device"])
    builtin, voices = model.conds, {}
    for lang, reference in cfg["voices"].items():
        if reference:
            model.prepare_conditionals(reference)
        voices[lang] = model.conds if reference else builtin
    lock = threading.Lock()  # one model, and generate() reads the shared model.conds

    def synth(text: str, lang: str) -> tuple[np.ndarray, int]:
        with lock:
            model.conds = voices[lang]
            wav = model.generate(text, language_id=lang)
        return wav.squeeze(0).numpy(), model.sr

    return synth


def load_voxcpm(cfg: dict[str, Any], device: str) -> Synth:
    """VoxCPM2 (voxcpm 2.0.3, voxcpm/core.py). It has no language id: it reads the language from the text."""
    import torch  # type: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    from voxcpm import VoxCPM  # type: ignore[import-not-found]

    ckpt = snapshot_download(cfg["repo_id"], revision=cfg["revision"])
    # No denoiser: it is for cleaning user-supplied prompt audio, which this server never accepts.
    model = VoxCPM(voxcpm_model_path=ckpt, zipenhancer_model_path=None, enable_denoiser=False,
                   optimize=cfg["optimize"], device=device)
    rate = model.tts_model.sample_rate
    anchors, voices = Path(tempfile.mkdtemp(prefix="voxcpm-voices-")), {}
    for lang, reference in cfg["voices"].items():
        if not reference:  # no contracted voice yet: one fixed synthetic voice per language
            torch.manual_seed(cfg["seed"])
            reference = anchors / f"{lang}.wav"
            reference.write_bytes(to_wav(model.generate(text=cfg["anchor_text"][lang]), rate))
        voices[lang] = str(reference)
    lock = threading.Lock()

    def synth(text: str, lang: str) -> tuple[np.ndarray, int]:
        with lock:
            wav = model.generate(text=text, reference_wav_path=voices[lang], cfg_value=cfg["cfg_value"],
                                 inference_timesteps=cfg["inference_timesteps"])
        return wav, rate

    return synth


def tts_app(title: str, engine: Synth, languages: dict[str, Any]) -> FastAPI:
    app = FastAPI(title=title)

    @app.post("/tts")
    async def tts(body: SpeakIn) -> Response:
        lang = body.language.split("-")[0]
        if lang not in languages:
            raise HTTPException(422, f"no approved voice for {lang!r}")
        samples, sample_rate = await asyncio.to_thread(engine, body.text, lang)
        return Response(to_wav(samples, sample_rate), media_type="audio/wav")

    return app


def create_app(synth: Synth | None = None) -> FastAPI:
    return tts_app("tts", synth or load_chatterbox(CONFIG), CONFIG["voices"])


def create_fallback_app(synth: Synth | None = None) -> FastAPI:
    cfg = CONFIG["fallback"]
    return tts_app("tts-fallback", synth or load_voxcpm(cfg, CONFIG["device"]), cfg["voices"])
