"""System 2 at the gateway. A delegate turn becomes a DelegateTask on the bus, and the call carries on. Results
are spoken between turns (never over the user or the bot), the same pattern as hermes-agent's background
delegation: completions surface as a new turn, never mid-turn. Results for a call that ended go to the callback
path (services/agent/bus.py has the delivery rules).

    ... DecisionGate -> System2Bridge -> TTS ...
"""
import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    DataFrame,
    EndFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    StartFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from services.agent.bus import CONFIG as BUS
from services.agent.bus import DelegateBus
from services.gateway.session import Session


@dataclass
class DelegateFrame(DataFrame):
    """DecisionGate -> System2Bridge: hand this turn to System 2. Not dropped when the user interrupts."""
    goal: str
    interruptible: bool = field(default=False, init=False)


class System2Bridge(FrameProcessor):
    def __init__(self, session: Session, bus: DelegateBus | None, cfg: dict[str, Any], lines: dict[str, dict[str, str]],
                 callback_channel: str, **kwargs):
        super().__init__(**kwargs)
        self._s, self._bus, self._cfg, self._lines, self._channel = session, bus, cfg, lines, callback_channel
        self._user_speaking = self._bot_speaking = self._responding = False
        self._pending: dict[str, float] = {}  # task_id -> submitted at (monotonic), until its result arrives
        self._told_slow: set[str] = set()
        self._results: list[dict[str, Any]] = []
        self._after = "0"  # last results-stream id read
        self._loop_task: asyncio.Task | None = None

    def _line(self, kind: str) -> str:
        lines = self._lines[kind]
        return lines.get(self._s.language.split("-")[0], lines["en"])

    @property
    def _idle(self) -> bool:
        return not (self._user_speaking or self._bot_speaking or self._responding)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, DelegateFrame):
            self._s.background(self._submit(frame.goal))
            return  # consumed here
        if isinstance(frame, StartFrame) and self._bus is not None:
            await self.push_frame(frame, direction)
            self._loop_task = self.create_task(self._loop(), name="system2_results")
            return
        if isinstance(frame, EndFrame | CancelFrame):
            await self._hang_up()
        elif isinstance(frame, UserStartedSpeakingFrame | UserStoppedSpeakingFrame):
            self._user_speaking = isinstance(frame, UserStartedSpeakingFrame)
        elif isinstance(frame, BotStartedSpeakingFrame | BotStoppedSpeakingFrame):
            self._bot_speaking = isinstance(frame, BotStartedSpeakingFrame)
        elif isinstance(frame, LLMFullResponseStartFrame | LLMFullResponseEndFrame):
            self._responding = isinstance(frame, LLMFullResponseStartFrame)
        await self.push_frame(frame, direction)

    async def _submit(self, goal: str) -> None:
        s = self._s
        deadline = datetime.now(UTC) + timedelta(seconds=self._cfg["deadline_secs"])
        task: dict[str, Any] = {"task_id": f"d-{uuid.uuid4().hex}", "session_id": s.session_id, "turn_id": s.turn_id,
                "goal": goal.strip(), "slots": {}, "language": s.language,
                "deadline": deadline.strftime("%Y-%m-%dT%H:%M:%SZ"), "callback_channel": self._channel}
        try:
            if self._bus is None or not task["goal"]:
                raise RuntimeError("System 2 is not configured" if self._bus is None else "no transcript to hand off")
            await asyncio.wait_for(self._bus.submit(task), self._cfg["submit_timeout_secs"])
        except Exception as e:  # the call never blocks on System 2: say so and carry on
            logger.warning(f"{s.turn_id}: delegate task not queued: {type(e).__name__}")
            s.emit_soon("delegate.failed", reason=type(e).__name__)
            await self.push_frame(TTSSpeakFrame(self._line("unavailable")))
            return
        self._pending[task["task_id"]] = time.monotonic()
        s.emit_soon("delegate.submitted", task_id=task["task_id"])

    async def _loop(self) -> None:
        assert self._bus is not None
        refresh = BUS["live_ttl_secs"] / 3
        next_refresh = 0.0
        while True:
            try:
                if time.monotonic() >= next_refresh:
                    await self._bus.set_live(self._s.session_id)
                    next_refresh = time.monotonic() + refresh
                for mid, result in await self._bus.results(self._s.session_id, self._after, self._cfg["poll_ms"]):
                    self._after = mid
                    self._pending.pop(result["task_id"], None)
                    self._results.append(result)
                await self._speak_when_idle()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # the bus is down: keep the call going, try again shortly
                logger.warning(f"System 2 results: {type(e).__name__}")
                await asyncio.sleep(self._cfg["poll_ms"] / 1000)

    async def _speak_when_idle(self) -> None:
        if not self._idle:
            return
        if self._results:
            result = self._results.pop(0)
            if self._bus is not None and await self._bus.claim(result["task_id"]):
                self._s.emit_soon("delegate.spoken", task_id=result["task_id"], status=result["status"])
                await self.push_frame(TTSSpeakFrame(result["spoken_summary"]))
            return
        slow = self._cfg["slow_notice_secs"]
        for task_id, at in self._pending.items():
            if task_id not in self._told_slow and time.monotonic() - at > slow:
                self._told_slow.add(task_id)  # once per task: the result still comes, now or by callback
                self._s.emit_soon("delegate.slow", task_id=task_id)
                await self.push_frame(TTSSpeakFrame(self._line("slow")))
                return

    async def _hang_up(self) -> None:
        """Not live first, then drain: see the delivery rules in services/agent/bus.py."""
        if self._loop_task:
            await self.cancel_task(self._loop_task)
            self._loop_task = None
        if self._bus is None:
            return
        try:
            await self._bus.clear_live(self._s.session_id)
            unread = await self._bus.results(self._s.session_id, self._after, block_ms=None)
            for result in self._results + [r for _, r in unread]:
                if await self._bus.callback(self._s.session_id, result, self._channel):
                    self._s.emit_soon("delegate.callback", task_id=result["task_id"], channel=self._channel)
            self._results.clear()
        except Exception as e:  # the agent's own check sends anything left here to the callback path
            logger.warning(f"System 2 hang-up drain: {type(e).__name__}")
