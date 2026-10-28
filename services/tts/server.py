"""TTS server: Chatterbox Multilingual behind HTTP, one sentence per request (the gateway sends sentences
as the Talker produces them). Runs on the GPU box, where `chatterbox-tts` and torch are installed:

    uvicorn --factory services.tts.server:create_app --port 8020
"""
import asyncio
import io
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


def create_app(synth: Synth | None = None) -> FastAPI:
    engine = synth or load_chatterbox(CONFIG)
    app = FastAPI(title="tts")

    @app.post("/tts")
    async def tts(body: SpeakIn) -> Response:
        lang = body.language.split("-")[0]
        if lang not in CONFIG["voices"]:
            raise HTTPException(422, f"no approved voice for {lang!r}")
        samples, sample_rate = await asyncio.to_thread(engine, body.text, lang)
        return Response(to_wav(samples, sample_rate), media_type="audio/wav")

    return app
