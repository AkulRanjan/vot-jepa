"""Gateway: one Pipecat pipeline per call.

    python -m services.gateway.bot -t webrtc     # browser client at http://localhost:7860
    python -m services.gateway.bot -t twilio     # phone, via Twilio media streams

The call's language comes from "language" in the WebRTC /start body or a TwiML <Stream> <Parameter>.
"""
import asyncio
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import aiohttp
import httpx
import yaml
from loguru import logger
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import EndWorkerFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_mute import MuteUntilFirstBotCompleteUserMuteStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from services.agent.bus import DelegateBus
from services.consent.store import Consent
from services.consent.userdata import AudioStore, EventStore
from services.decision import settings
from services.decision.provider import DecisionProvider
from services.decision.providers.http import HttpDecisionProvider
from services.gateway.latency import LatencyProbe
from services.gateway.processors import AudioFormatGuard, DecisionGate, TurnAudioBuffer, TurnRouter, tool_handler
from services.gateway.session import Session
from services.gateway.stt import VllmRealtimeSTTService
from services.gateway.system2 import PlaybackProbe, System2Bridge
from services.gateway.tts import HttpTTSService
from services.talker.client import build_talker, tool_schemas

CFG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["gateway"]
RATE = CFG["sample_rate"]
os.environ.setdefault("PIPECAT_LOG_LLM_CONTEXT", "off")  # read once by pipecat; keeps transcripts out of LLM logs
# Pipecat log lines at INFO and above that end with user text (raw tool arguments, an unspoken sentence).
REDACT_AFTER = ("Failed to parse function call arguments:", "service is no longer usable, not speaking")


def redact(record) -> bool:
    for marker in REDACT_AFTER:
        if (i := record["message"].find(marker)) >= 0:
            record["message"] = record["message"][: i + len(marker)] + " [redacted]"
    return True


def quiet_logs() -> None:
    """Pipecat logs transcripts, contexts and TTS text at DEBUG and its runner enables DEBUG; user text must never
    reach logs (CLAUDE.md), so every call runs at the configured level, with the known text-bearing lines redacted."""
    logger.remove()
    logger.add(sys.stderr, level=CFG["log_level"], filter=redact, backtrace=False, diagnose=False)  # no locals


def call_language(requested: object) -> str | None:
    """The enabled language matching the caller's request on the primary subtag, or None."""
    if not isinstance(requested, str):
        return None
    return next((lang for lang in CFG["languages"] if lang.split("-")[0] == requested.split("-")[0].lower()), None)


def call_body(runner_args: RunnerArguments) -> object:
    """WebRTC: the /start request body. Twilio: the TwiML <Stream> <Parameter>s."""
    data = runner_args.call_data
    return data.body if data is not None and data.body else runner_args.body


async def fetch_consent(user_id: str) -> Consent | None:
    """The user's active consent. Any failure means no consent, so nothing is persisted (fails closed)."""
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
    except Exception as e:  # the type only: httpx messages carry the URL, which carries the user id
        logger.warning(f"consent lookup failed, treating the call as unconsented: {type(e).__name__}")
        return None


async def open_session(body: object, var_dir: Path | None = None) -> Session:
    var = Path(var_dir or os.environ.get("VA_VAR_DIR", "var"))
    user_id = body.get("user_id") if isinstance(body, dict) and CFG["trust_client_user_id"] else None
    # sqlite DDL and YAML reads: off the event loop, so a new call never stalls live ones
    events, audio, policy = await asyncio.to_thread(
        lambda: (EventStore(var / "events.sqlite"), AudioStore(var / "user_audio"), settings.load()))
    return Session(
        session_id=f"s-{uuid.uuid4().hex}",
        consent=await fetch_consent(user_id) if isinstance(user_id, str) and user_id else None,
        # The browser test client sends no body: VA_DEFAULT_LANGUAGE runs a whole gateway in one language.
        language=(call_language(body.get("language") if isinstance(body, dict) else None)
                  or call_language(os.environ.get("VA_DEFAULT_LANGUAGE")) or CFG["default_language"]),
        events=events, audio=audio, policy=policy, consent_source=fetch_consent,
    )


@dataclass
class TurnDetectors:
    vad: SileroVADAnalyzer
    strategies: UserTurnStrategies


async def turn_detectors() -> TurnDetectors:
    """Silero and Smart Turn load ONNX sessions synchronously; built in threads so live calls keep their audio."""
    vad, smart_turn = await asyncio.gather(asyncio.to_thread(SileroVADAnalyzer),
                                           asyncio.to_thread(LocalSmartTurnAnalyzerV3))
    return TurnDetectors(vad, UserTurnStrategies(stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=smart_turn)]))


def build_pipeline(session: Session, source: FrameProcessor, sink: FrameProcessor, *, decider: DecisionProvider,
                   http: aiohttp.ClientSession, detectors: TurnDetectors, stt: FrameProcessor | None = None,
                   recording_notice: bool = False, bus: DelegateBus | None = None,
                   callback_channel: str = "push", audio_feedback: bool = True) -> Pipeline:
    """`audio_feedback`: the sink is a real output transport (bot-speaking frames); False for replays."""
    talker = build_talker(session.language, talker_stall(session))
    talker.register_function(None, tool_handler(session, tuple(CFG["tools"]), CFG["confirm_words"]))
    context = LLMContext(tools=ToolsSchema(standard_tools=tool_schemas(CFG["tools"])))
    user_agg, assistant_agg = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
        vad_analyzer=detectors.vad, user_turn_strategies=detectors.strategies,
        user_turn_stop_timeout=CFG["turn_stop_timeout_secs"],
        # The notice must be heard in full before anything is recorded (all-party consent states).
        user_mute_strategies=[MuteUntilFirstBotCompleteUserMuteStrategy()] if recording_notice else [],
    ))
    asr = stt or VllmRealtimeSTTService(
        url=CFG["endpoints"]["asr"], model=CFG["endpoints"]["asr_model"], preroll_secs=CFG["audio_preroll_secs"],
        connect_timeout_secs=CFG["asr_connect_timeout_secs"], reconnect_secs=CFG["asr_reconnect_secs"],
        done_timeout_secs=CFG["asr_done_timeout_secs"], ttfs_p99_secs=CFG["asr_ttfs_p99_secs"],
        apology=line(CFG["asr_down_apology"], session),
    )
    tts = HttpTTSService(
        base_url=CFG["endpoints"]["tts"], fallback_url=CFG["endpoints"]["tts_fallback"], aiohttp_session=http,
        language=session.language, timeout_secs=CFG["tts_timeout_secs"],
        on_fallback=lambda why: session.emit_soon("tts.fallback", reason=why),
    )
    tts.add_event_handler("on_usable_changed", end_call_when_mute(session))
    bridge = System2Bridge(session, bus, CFG["system2"], CFG["system2_lines"], callback_channel,
                           audio_feedback=audio_feedback)
    session.announce = bridge.say_notice
    return Pipeline([
        source,
        AudioFormatGuard(RATE, "transport input"),
        TurnAudioBuffer(session, RATE, CFG["audio_preroll_secs"], CFG["audio_max_turn_secs"]),
        asr,
        user_agg,
        TurnRouter(session, decider, tuple(CFG["tools"]), session.policy.timeout_ms, RATE),
        talker,
        DecisionGate(session, CFG["filler"]),
        bridge,
        tts,
        AudioFormatGuard(RATE, "TTS output"),
        sink,
        PlaybackProbe(bridge.played),  # after the output transport: what reaches it has been played
        assistant_agg,
    ])


def pipeline_params() -> PipelineParams:
    return PipelineParams(audio_in_sample_rate=RATE, audio_out_sample_rate=RATE, enable_metrics=True)


def line(lines: dict[str, str], session: Session) -> str:
    return lines.get(session.language.split("-")[0], lines["en"])


def end_call_when_mute(session: Session):
    """Pipecat gives up on the TTS after repeated silent sentences (both voices down): end the call rather than hold
    the caller in silence (playbook: drop the call cleanly and log it)."""
    async def on_usable_changed(processor: FrameProcessor, usable: bool):
        if not usable:
            session.emit_soon("tts.down")
            await processor.push_frame(EndWorkerFrame(reason="no TTS voice can speak"))

    return on_usable_changed


def talker_stall(session: Session):
    async def on_stall(failed: bool) -> str | None:
        if session.decision is not None and (await session.resolve_route())[1] in ("ignore", "delegate"):
            return None  # nothing of the Talker's is spoken on these routes anyway
        session.emit_soon("talker.failed" if failed else "talker.retried")
        return line(CFG["talker_down_apology" if failed else "talker_retry_line"], session)

    return on_stall


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    quiet_logs()
    session, detectors = await asyncio.gather(open_session(call_body(runner_args)), turn_detectors())
    decider = HttpDecisionProvider(CFG["endpoints"]["decision"])
    bus = DelegateBus.connect(os.environ.get("VA_BUS_URL")) if CFG["system2"]["enabled"] else None
    # Phone calls get their System 2 results by a call back once they hang up; app calls by a push.
    channel = "phone_callback" if runner_args.call_data is not None else "push"
    async with aiohttp.ClientSession() as http:
        pipeline = build_pipeline(session, transport.input(), transport.output(), decider=decider, http=http,
                                  detectors=detectors, recording_notice=True, bus=bus, callback_channel=channel)
        worker = PipelineWorker(pipeline, params=pipeline_params(), observers=[LatencyProbe(session)])
        runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            session.emit_soon("session.started")
            # Several states require all-party notice before a call is recorded. The bridge speaks it first,
            # uninterruptibly (Pipecat releases the user mute on an error before the bot speaks), and recording
            # starts only once it has been played in full (System2Bridge, PlaybackProbe).
            assert session.announce is not None
            session.announce(line(CFG["recording_notice"], session))

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            session.emit_soon("session.ended")
            await runner.cancel()

        await runner.add_workers(worker)
        await runner.run()
    await decider.aclose()
    await session.flush()  # first: background writes (mark_spoken) still need the bus
    if bus is not None:
        await bus.aclose()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, {
        "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        "twilio": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
    })
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
