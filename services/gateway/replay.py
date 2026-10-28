"""WAV replay: plays a recording through the real gateway pipeline in real time and reports what happened.
Used by tests/integration and evals/golden_eval.py. Needs the model servers (infra/docker-compose.yml) running.

    python -m services.gateway.replay path/to/clip.wav
"""
import asyncio
import json
import sys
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
from services.gateway.bot import CFG, RATE, build_pipeline, open_session, pipeline_params
from services.gateway.latency import LatencyProbe

FRAME_SECS = 0.02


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


async def replay(wav: Path, var_dir: Path, *, trailing_silence_secs: float = 2.0, quiet_secs: float = 2.0,
                 timeout_secs: float = 60.0) -> dict[str, Any]:
    pcm = read_wav(wav)
    session = await open_session({}, var_dir)
    recorder, probe = Recorder(), LatencyProbe(session)
    decider = HttpDecisionProvider(CFG["endpoints"]["decision"])
    step = int(RATE * FRAME_SECS) * 2
    async with aiohttp.ClientSession() as http:
        pipeline = build_pipeline(session, IdentityFilter(), IdentityFilter(), decider=decider, http=http)
        worker = PipelineWorker(pipeline, params=pipeline_params(), observers=[probe, recorder],
                                cancel_on_idle_timeout=False)
        started = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def on_started(worker, frame):
            started.set()

        async def feed():
            await asyncio.wait_for(started.wait(), 10)
            deadline = time.monotonic() + timeout_secs
            audio = pcm + b"\x00" * (int(RATE * trailing_silence_secs) * 2)
            for i in range(0, len(audio), step):  # real time, so VAD and Smart Turn see what a live call gives them
                await worker.queue_frame(InputAudioRawFrame(audio[i:i + step], RATE, 1))
                await asyncio.sleep(FRAME_SECS)
            silence = b"\x00" * step
            while time.monotonic() - recorder.last_activity < quiet_secs and time.monotonic() < deadline:
                await worker.queue_frame(InputAudioRawFrame(silence, RATE, 1))
                await asyncio.sleep(FRAME_SECS)
            await worker.queue_frame(EndFrame())

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), feed())
    await decider.aclose()
    return {
        "transcript": " ".join(recorder.transcripts),
        "spoken": " ".join(recorder.spoken),
        "tool_calls": session.tool_calls,
        "latency_ms": probe.turns,
        "events": session.events.all(),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay(Path(sys.argv[1]), Path("var/replay"))), indent=2, default=str))
