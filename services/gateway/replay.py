"""WAV replay: plays recordings through the real gateway pipeline in real time and reports what happened.
Used by tests/integration and evals/golden_eval.py. Needs the model servers (infra/docker-compose.yml) running.

    python -m services.gateway.replay clip.wav [followup.wav ...] [--language es-US]

Each extra WAV is a later user turn, played once the bot has gone quiet (e.g. "yes" after a confirmation question).
"""
import argparse
import asyncio
import json
import time
import wave
from pathlib import Path
from typing import Any

import aiohttp
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.workers.runner import WorkerRunner

from services.decision.providers.http import HttpDecisionProvider
from services.gateway.bot import (
    CFG,
    RATE,
    build_pipeline,
    call_language,
    open_session,
    pipeline_params,
    quiet_logs,
    turn_detectors,
)
from services.gateway.latency import LatencyProbe

FRAME_SECS = 0.02
SETTINGS = CFG["replay"]


def read_wav(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        # Replay never resamples: clips are stored at 16 kHz mono by data/pipeline/ingest (one resample, at ingest).
        assert fmt == (RATE, 1, 2), f"{path}: {fmt}, need ({RATE} Hz, mono, 16-bit)"
        return w.readframes(w.getnframes())


class Recorder(BaseObserver):
    def __init__(self):
        super().__init__(observe_every_push=False)
        self.transcripts: list[str] = []
        self.spoken: list[str] = []
        self.last_activity = time.monotonic()

    async def on_push_frame(self, data: FramePushed):
        f = data.frame
        if isinstance(f, TranscriptionFrame):
            self.transcripts.append(f.text)
        elif isinstance(f, TTSTextFrame):
            self.spoken.append(f.text)
        if isinstance(f, TranscriptionFrame | LLMTextFrame | LLMFullResponseEndFrame | TTSAudioRawFrame | TTSTextFrame):
            self.last_activity = time.monotonic()


async def replay(wav: Path, var_dir: Path, *, language: str | None = None,
                 followups: tuple[Path, ...] = ()) -> dict[str, Any]:
    clips = [read_wav(w) for w in (wav, *followups)]
    if language is not None and call_language(language) is None:
        raise ValueError(f"{wav}: language {language} is not enabled in services/gateway/config.yaml")
    quiet_logs()
    session, detectors = await asyncio.gather(open_session({"language": language}, var_dir), turn_detectors())
    recorder, probe = Recorder(), LatencyProbe(session)
    decider = HttpDecisionProvider(CFG["endpoints"]["decision"])
    step = int(RATE * FRAME_SECS) * 2
    async with aiohttp.ClientSession() as http:
        pipeline = build_pipeline(session, IdentityFilter(), IdentityFilter(), decider=decider, http=http,
                                  detectors=detectors, audio_feedback=False)
        worker = PipelineWorker(pipeline, params=pipeline_params(), observers=[probe, recorder],
                                cancel_on_idle_timeout=False)
        started = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def on_started(worker, frame):
            started.set()

        async def play(audio: bytes):  # real time, so VAD and Smart Turn see what a live call gives them
            for i in range(0, len(audio), step):
                await worker.queue_frame(InputAudioRawFrame(audio[i:i + step], RATE, 1))
                await asyncio.sleep(FRAME_SECS)

        async def until_quiet(deadline: float):
            silence = b"\x00" * step
            while time.monotonic() - recorder.last_activity < SETTINGS["quiet_secs"] and time.monotonic() < deadline:
                await worker.queue_frame(InputAudioRawFrame(silence, RATE, 1))
                await asyncio.sleep(FRAME_SECS)

        def silence(secs: float) -> bytes:
            return b"\x00" * (int(RATE * secs) * 2)

        async def feed():
            await asyncio.wait_for(started.wait(), 10)
            deadline = time.monotonic() + SETTINGS["timeout_secs"]
            for n, pcm in enumerate(clips):
                lead = silence(SETTINGS["followup_gap_secs"]) if n else b""
                await play(lead + pcm + silence(SETTINGS["trailing_silence_secs"]))
                recorder.last_activity = time.monotonic()
                await until_quiet(deadline)
            await worker.queue_frame(EndFrame())

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), feed())
    await decider.aclose()
    await session.flush()
    return {
        "transcript": " ".join(recorder.transcripts),
        "spoken": " ".join(recorder.spoken),
        "tool_calls": session.tool_calls,
        "latency_ms": probe.turns,
        "events": [e for e in session.events.all() if e["session_id"] == session.session_id],  # a shared store
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+", type=Path)
    ap.add_argument("--language")
    a = ap.parse_args()
    result = asyncio.run(replay(a.wavs[0], Path("var/replay"), language=a.language, followups=tuple(a.wavs[1:])))
    print(json.dumps(result, indent=2, default=str))
