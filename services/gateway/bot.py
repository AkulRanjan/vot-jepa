"""Gateway: one Pipecat pipeline per call.

    python -m services.gateway.bot -t webrtc     # browser client at http://localhost:7860
    python -m services.gateway.bot -t twilio     # phone, via Twilio media streams
"""
import os
import uuid
from pathlib import Path
from urllib.parse import quote

import aiohttp
import httpx
import yaml
from loguru import logger
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

from services.consent.store import Consent
from services.consent.userdata import AudioStore, EventStore
from services.decision import settings
from services.decision.provider import DecisionProvider
from services.decision.providers.http import HttpDecisionProvider
from services.gateway.latency import LatencyProbe
from services.gateway.processors import AudioFormatGuard, DecisionGate, TurnAudioBuffer, TurnRouter, tool_handler
from services.gateway.session import Session
from services.gateway.stt import VllmRealtimeSTTService
from services.gateway.tts import ChatterboxTTSService
from services.talker.client import build_talker, tool_schemas

CFG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["gateway"]
RATE = CFG["sample_rate"]


async def fetch_consent(user_id: str) -> Consent | None:
    """Session check at call start. Any failure means no consent, so nothing is persisted (fails closed)."""
    try:
        async with httpx.AsyncClient(base_url=CFG["endpoints"]["consent"],
                                     timeout=CFG["consent_timeout_ms"] / 1000) as client:
            r = await client.get(f"/users/{quote(user_id, safe='')}/consent")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        body = r.json()
        body.pop("active", None)
        return Consent(**body)
    except Exception as e:
        logger.warning(f"consent lookup failed, treating the call as unconsented: {type(e).__name__}: {e}")
        return None


async def open_session(body: object, var_dir: Path | None = None) -> Session:
    var = Path(var_dir or os.environ.get("VA_VAR_DIR", "var"))
    user_id = body.get("user_id") if isinstance(body, dict) and CFG["trust_client_user_id"] else None
    return Session(
        session_id=f"s-{uuid.uuid4().hex}",
        consent=await fetch_consent(user_id) if isinstance(user_id, str) and user_id else None,
        language=CFG["default_language"],
        events=EventStore(var / "events.sqlite"),
        audio=AudioStore(var / "user_audio"),
        policy=settings.load(),
    )


def build_pipeline(session: Session, source: FrameProcessor, sink: FrameProcessor, *, decider: DecisionProvider,
                   http: aiohttp.ClientSession, stt: FrameProcessor | None = None) -> Pipeline:
    talker = build_talker()
    talker.register_function(None, tool_handler(session))
    context = LLMContext(tools=ToolsSchema(standard_tools=tool_schemas(CFG["tools"])))
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())  # default stop: Smart Turn v3
    )
    asr = stt or VllmRealtimeSTTService(
        url=CFG["endpoints"]["asr"], model=CFG["endpoints"]["asr_model"], preroll_secs=CFG["audio_preroll_secs"],
        connect_timeout_secs=CFG["asr_connect_timeout_secs"], reconnect_secs=CFG["asr_reconnect_secs"],
        apology=line(CFG["asr_down_apology"], session),
    )
    return Pipeline([
        source,
        AudioFormatGuard(RATE, "transport input"),
        TurnAudioBuffer(session, RATE, CFG["audio_preroll_secs"], CFG["audio_max_turn_secs"]),
        asr,
        user_agg,
        TurnRouter(session, decider, tuple(CFG["tools"]), session.policy.timeout_ms, RATE),
        talker,
        DecisionGate(session, CFG["filler"]),
        ChatterboxTTSService(base_url=CFG["endpoints"]["tts"], aiohttp_session=http, language=session.language),
        AudioFormatGuard(RATE, "TTS output"),
        sink,
        assistant_agg,
    ])


def pipeline_params() -> PipelineParams:
    return PipelineParams(audio_in_sample_rate=RATE, audio_out_sample_rate=RATE, enable_metrics=True)


def line(lines: dict[str, str], session: Session) -> str:
    return lines.get(session.language.split("-")[0], lines["en"])


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    session = await open_session(runner_args.body)
    decider = HttpDecisionProvider(CFG["endpoints"]["decision"])
    async with aiohttp.ClientSession() as http:
        pipeline = build_pipeline(session, transport.input(), transport.output(), decider=decider, http=http)
        worker = PipelineWorker(pipeline, params=pipeline_params(), observers=[LatencyProbe(session)])
        runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            await session.emit("session.started")
            # Several states require all-party notice before a call is recorded.
            await worker.queue_frames([TTSSpeakFrame(line(CFG["recording_notice"], session))])

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            await session.emit("session.ended")
            await runner.cancel()

        await runner.add_workers(worker)
        await runner.run()
    await decider.aclose()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, {
        "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        "twilio": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
    })
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
