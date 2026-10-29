"""System 2 at the gateway. A delegate turn becomes a DelegateTask on the bus, and the call carries on. Results
are spoken between turns (never over the user, the bot, or a reply on its way), the same pattern as hermes-agent's
background delegation: completions surface as a new turn, never mid-turn. Results for a call that ended go to the
callback path (services/agent/bus.py has the delivery rules).

    ... DecisionGate -> System2Bridge -> TTS ...

A result counts as delivered once the bot has finished saying it. If the user interrupts it, it goes back in the
queue, and if the call ends first, to the callback. The gateway claims a result before speaking it (one deliverer
per task) and keeps the claim, so whatever it could not finish it hands to the callback itself.
"""
import asyncio
import re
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
    InterruptionFrame,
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

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class DelegateFrame(DataFrame):
    """DecisionGate -> System2Bridge: hand this turn to System 2. Not dropped when the user interrupts."""
    goal: str
    interruptible: bool = field(default=False, init=False)


@dataclass
class _Speaking:
    result: dict[str, Any]
    since: float
    attempts: int
    started: bool = False  # the bot began saying it


class System2Bridge(FrameProcessor):
    def __init__(self, session: Session, bus: DelegateBus | None, cfg: dict[str, Any], lines: dict[str, dict[str, str]],
                 callback_channel: str, **kwargs):
        super().__init__(**kwargs)
        self._s, self._bus, self._cfg, self._lines, self._channel = session, bus, cfg, lines, callback_channel
        self._owner = f"gateway:{session.session_id}"
        self._user_speaking = self._bot_speaking = self._responding = False
        self._last_activity = time.monotonic()
        self._pending: dict[str, float] = {}  # task_id -> submitted at, until its result arrives
        self._abandoned: set[str] = set()  # the caller was told it failed: a late result is not spoken
        self._told_slow: set[str] = set()
        self._results: list[tuple[dict[str, Any], int]] = []  # (result, attempts so far): arrived, not yet spoken
        self._unspoken: list[dict[str, Any]] = []  # the TTS never managed to say these: callback at hang-up
        self._owned: set[str] = set()  # task_ids this gateway claimed
        self._speaking: _Speaking | None = None
        self._after = "0"  # last results-stream id read
        self._loop_task: asyncio.Task | None = None

    def _line(self, kind: str) -> str:
        lines = self._lines[kind]
        return lines.get(self._s.language.split("-")[0], lines["en"])

    @property
    def _idle(self) -> bool:
        """Nobody is talking, no reply is in flight, and it has been quiet for a moment: after the user stops
        talking, a reply is usually being prepared (decision, Talker) before any frame shows it."""
        busy = self._user_speaking or self._bot_speaking or self._responding or self._speaking is not None
        return not busy and time.monotonic() - self._last_activity >= self._cfg["quiet_secs"]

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
        else:
            self._observe(frame)
        await self.push_frame(frame, direction)

    def _observe(self, frame: Frame) -> None:
        if isinstance(frame, UserStartedSpeakingFrame | UserStoppedSpeakingFrame):
            self._user_speaking = isinstance(frame, UserStartedSpeakingFrame)
        elif isinstance(frame, LLMFullResponseStartFrame | LLMFullResponseEndFrame):
            self._responding = isinstance(frame, LLMFullResponseStartFrame)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            if self._speaking:
                self._speaking.started = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            if self._speaking and self._speaking.started:
                done, self._speaking = self._speaking, None
                if self._bus is not None:
                    self._s.background(self._mark_spoken(done.result["task_id"]))
                self._s.emit_soon("delegate.spoken", task_id=done.result["task_id"], status=done.result["status"])
        elif isinstance(frame, InterruptionFrame):
            self._responding = False  # the reply's end frame may have been flushed with it
            if self._speaking:  # cut off: say it again at the next quiet moment
                self._results.insert(0, (self._speaking.result, self._speaking.attempts))
                self._speaking = None
        else:
            return
        self._last_activity = time.monotonic()

    async def _mark_spoken(self, task_id: str) -> None:
        try:
            await self._bus.mark_spoken(task_id)  # type: ignore[union-attr]
        except Exception as e:  # worst case the caller also gets it by callback
            logger.warning(f"System 2 mark spoken: {type(e).__name__}")

    async def _submit(self, goal: str) -> None:
        s = self._s
        deadline = datetime.now(UTC) + timedelta(seconds=self._cfg["deadline_secs"])
        task: dict[str, Any] = {
            "task_id": f"d-{uuid.uuid4().hex}", "session_id": s.session_id, "turn_id": s.turn_id,
            "goal": goal.strip(), "slots": {}, "language": s.language,
            "deadline": deadline.strftime("%Y-%m-%dT%H:%M:%SZ"), "callback_channel": self._channel}
        try:
            if self._bus is None or not task["goal"]:
                raise RuntimeError("System 2 is not configured" if self._bus is None else "no transcript to hand off")
            await asyncio.wait_for(self._bus.submit(task), self._cfg["submit_timeout_secs"])
        except Exception as e:  # the call never blocks on System 2: say so and carry on
            # The task may have been queued after all (a timeout after the write): its result is not spoken.
            self._abandoned.add(task["task_id"])
            logger.warning(f"{s.turn_id}: delegate task not queued: {type(e).__name__}")
            s.emit_soon("delegate.failed", reason=type(e).__name__)
            await self.push_frame(TTSSpeakFrame(self._line("unavailable")))
            return
        self._pending[task["task_id"]] = time.monotonic()
        s.emit_soon("delegate.submitted", task_id=task["task_id"])

    async def _loop(self) -> None:
        assert self._bus is not None
        next_refresh = 0.0
        while True:
            try:
                if time.monotonic() >= next_refresh:
                    await self._bus.set_live(self._s.session_id)
                    next_refresh = time.monotonic() + BUS["live_refresh_secs"]
                for mid, result in await self._bus.results(self._s.session_id, self._after, self._cfg["poll_ms"]):
                    self._after = mid
                    await self._arrived(result)
                self._check_speaking()
                await self._check_overdue()
                await self._speak_when_idle()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # the bus is down: keep the call going, try again shortly
                logger.warning(f"System 2 results: {type(e).__name__}")
                await asyncio.sleep(self._cfg["poll_ms"] / 1000)

    async def _arrived(self, result: dict[str, Any]) -> None:
        task_id = result["task_id"]
        self._pending.pop(task_id, None)
        if task_id in self._abandoned:
            if await self._bus.claim(task_id, self._owner):  # type: ignore[union-attr]  # the caller heard it failed
                self._s.emit_soon("delegate.discarded", task_id=task_id)
        elif task_id not in self._owned and all(r["task_id"] != task_id for r, _ in self._results):
            self._results.append((result, 0))  # the agent may publish a task twice: speak it once

    def _check_speaking(self) -> None:
        """A result the bot never started saying (the TTS failed) gets one more try, then waits for the callback."""
        sp = self._speaking
        if sp and not sp.started and time.monotonic() - sp.since > self._cfg["speak_timeout_secs"]:
            self._speaking = None
            if sp.attempts < 2:
                self._results.insert(0, (sp.result, sp.attempts))
            else:
                self._s.emit_soon("delegate.unspoken", task_id=sp.result["task_id"])
                self._unspoken.append(sp.result)

    async def _check_overdue(self) -> None:
        """The gateway keeps its own deadline: if no result came (no worker, a lost task), say it failed."""
        limit = self._cfg["deadline_secs"] + self._cfg["deadline_grace_secs"]
        for task_id, at in list(self._pending.items()):
            if time.monotonic() - at > limit and self._idle:
                del self._pending[task_id]
                self._abandoned.add(task_id)
                self._s.emit_soon("delegate.overdue", task_id=task_id)
                await self.push_frame(TTSSpeakFrame(self._line("failed")))
                return

    async def _speak_when_idle(self) -> None:
        if not self._idle:
            return
        if self._results:
            result, attempts = self._results.pop(0)
            self._speaking = _Speaking(result, time.monotonic(), attempts + 1)  # before the claim: see _hang_up
            if result["task_id"] not in self._owned:
                if not await self._bus.claim(result["task_id"], self._owner):  # type: ignore[union-attr]
                    self._speaking = None  # someone else delivered it
                    return
                self._owned.add(result["task_id"])
            for sentence in filter(None, SENTENCE_END.split(result["spoken_summary"].strip())):
                await self.push_frame(TTSSpeakFrame(sentence))  # one TTS request per sentence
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
            unread = [r for _, r in await self._bus.results(self._s.session_id, self._after, block_ms=None)
                      if r["task_id"] not in self._abandoned]
            left = ([self._speaking.result] if self._speaking else []) + [r for r, _ in self._results] \
                + self._unspoken + unread
            for result in left:
                # Owner-aware: a result this gateway claimed (even a claim that landed just as it hung up) is
                # handed over; one nobody claimed is claimed for the callback.
                if await self._bus.callback(self._s.session_id, result, self._channel, owner=self._owner):
                    self._s.emit_soon("delegate.callback", task_id=result["task_id"], channel=self._channel)
            self._results.clear()
            self._speaking = None
        except Exception as e:  # the agent's sweep sends anything left here to the callback path
            logger.warning(f"System 2 hang-up drain: {type(e).__name__}")
