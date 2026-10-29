"""System 2 at the gateway. A delegate turn becomes a DelegateTask on the bus, and the call carries on. Results
are spoken between turns (never over the user, the bot, or a reply on its way), the same pattern as hermes-agent's
background delegation: completions surface as a new turn, never mid-turn. Results for a call that ended go to the
callback path (services/agent/bus.py has the delivery rules).

    ... DecisionGate -> System2Bridge -> TTS ...

Everything the bridge says (results and its own lines) goes through one queue, one utterance at a time. An
utterance is pushed one sentence per TTSSpeakFrame; Pipecat's output transport sends a BotStoppedSpeakingFrame after
each sentence's audio, so the utterance is done when every sentence has stopped. A result counts as delivered only
then. If the user interrupts it, or the TTS never says it, it goes back in the queue (up to max_speak_attempts),
and if the call ends first, to the callback. The gateway claims a result before speaking it (one deliverer per
task) and keeps the claim, so whatever it could not finish it hands to the callback itself.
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
    LLMTextFrame,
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
class _Utterance:
    sentences: list[str]
    result: dict[str, Any] | None = None  # None: one of the bridge's own lines
    attempts: int = 0


@dataclass
class _InFlight:
    utterance: _Utterance
    left: int  # sentences not finished yet
    progress_at: float
    started: bool = False  # the current sentence's audio began


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_END.split(text.strip()) if s]


class System2Bridge(FrameProcessor):
    def __init__(self, session: Session, bus: DelegateBus | None, cfg: dict[str, Any], lines: dict[str, dict[str, str]],
                 callback_channel: str, **kwargs):
        super().__init__(**kwargs)
        self._s, self._bus, self._cfg, self._lines, self._channel = session, bus, cfg, lines, callback_channel
        self._owner = f"gateway:{session.session_id}"
        self._user_speaking = self._bot_speaking = self._responding = False
        self._last_activity = time.monotonic()
        self._other_speech_until = 0.0  # speech that is not ours passed through: wait for it to be said
        self._pending: dict[str, float] = {}  # task_id -> submitted at, until its result arrives
        self._abandoned: set[str] = set()  # the caller was told it failed: a late result is not spoken
        self._told_slow: set[str] = set()
        self._queue: list[_Utterance] = []
        self._flight: _InFlight | None = None
        self._unspoken: list[dict[str, Any]] = []  # gave up saying these: callback at hang-up
        self._owned: set[str] = set()  # task_ids this gateway claimed
        self._settling: set[asyncio.Task] = set()  # mark_spoken writes in flight
        self._after = "0"  # last results-stream id read
        self._loop_task: asyncio.Task | None = None

    def _line(self, kind: str) -> str:
        lines = self._lines[kind]
        return lines.get(self._s.language.split("-")[0], lines["en"])

    @property
    def _idle(self) -> bool:
        """Nobody is talking, nothing is on its way to the TTS, and it has been quiet for a moment (after the user
        stops, a reply is usually being prepared before any frame shows it)."""
        now = time.monotonic()
        busy = self._user_speaking or self._bot_speaking or self._responding or self._flight is not None
        return not busy and now >= self._other_speech_until and now - self._last_activity >= self._cfg["quiet_secs"]

    # --- frames ---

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
        now = time.monotonic()
        if isinstance(frame, UserStartedSpeakingFrame | UserStoppedSpeakingFrame):
            self._user_speaking = isinstance(frame, UserStartedSpeakingFrame)
        elif isinstance(frame, LLMFullResponseStartFrame | LLMFullResponseEndFrame):
            self._responding = isinstance(frame, LLMFullResponseStartFrame)
        elif isinstance(frame, LLMTextFrame | TTSSpeakFrame):
            # The Talker's (or the gateway's) speech, on its way to the TTS: busy until the bot has said it, or the
            # TTS has had time for both voices.
            self._other_speech_until = now + self._cfg["other_speech_grace_secs"]
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            if self._flight:
                self._flight.started, self._flight.progress_at = True, now
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._other_speech_until = 0.0
            if self._flight and self._flight.started:
                self._flight.left -= 1
                self._flight.started, self._flight.progress_at = False, now
                if self._flight.left <= 0:
                    self._finished(self._flight.utterance)
        elif isinstance(frame, InterruptionFrame):
            self._responding = False  # the reply's end frame may have been flushed with it
            if self._flight:  # cut off
                self._retry(self._flight.utterance, "interrupted")
        else:
            return
        self._last_activity = now

    def _finished(self, utterance: _Utterance) -> None:
        self._flight = None
        if utterance.result is not None:
            task_id = utterance.result["task_id"]
            self._settle(task_id)
            self._s.emit_soon("delegate.spoken", task_id=task_id, status=utterance.result["status"])

    def _retry(self, utterance: _Utterance, why: str) -> None:
        """Results go back to the front of the queue, up to max_speak_attempts, then wait for the callback; the
        bridge's own lines are not repeated."""
        self._flight = None
        if utterance.result is None:
            return
        utterance.attempts += 1
        if utterance.attempts < self._cfg["max_speak_attempts"]:
            self._queue.insert(0, utterance)
        else:
            self._unspoken.append(utterance.result)
            self._s.emit_soon("delegate.unspoken", task_id=utterance.result["task_id"], reason=why)

    def _say(self, text: str) -> None:
        self._queue.append(_Utterance(sentences(text)))

    def _settle(self, task_id: str) -> None:
        """Spoken, or the caller was told it failed: either way it must never be called back."""
        if self._bus is not None:
            t = asyncio.get_running_loop().create_task(self._mark_spoken(task_id))
            self._settling.add(t)
            t.add_done_callback(self._settling.discard)

    async def _mark_spoken(self, task_id: str) -> None:
        try:
            await self._bus.mark_spoken(task_id)  # type: ignore[union-attr]
        except Exception as e:  # worst case the caller also gets it by callback
            logger.warning(f"System 2 mark spoken: {type(e).__name__}")

    # --- submitting ---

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
            # The write may have landed after all (a timeout): its result must be neither spoken nor called back.
            self._abandoned.add(task["task_id"])
            self._settle(task["task_id"])
            logger.warning(f"{s.turn_id}: delegate task not queued: {type(e).__name__}")
            s.emit_soon("delegate.failed", reason=type(e).__name__)
            if self._bus is None:
                await self.push_frame(TTSSpeakFrame(self._line("unavailable")))  # no queue runs without a bus
            else:
                self._say(self._line("unavailable"))
            return
        self._pending[task["task_id"]] = time.monotonic()
        s.emit_soon("delegate.submitted", task_id=task["task_id"])

    # --- the results loop ---

    async def _loop(self) -> None:
        assert self._bus is not None
        next_refresh = 0.0
        while True:
            # Local checks first: they need no bus, so they still run when Valkey is down.
            self._check_flight()
            self._check_overdue()
            self._check_slow()
            try:
                if time.monotonic() >= next_refresh:
                    await self._bus.set_live(self._s.session_id)
                    next_refresh = time.monotonic() + BUS["live_refresh_secs"]
                for mid, result in await self._bus.results(self._s.session_id, self._after, self._cfg["poll_ms"]):
                    self._after = mid
                    await self._arrived(result)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # the bus is down: keep the call going, try again shortly
                logger.warning(f"System 2 results: {type(e).__name__}")
                await asyncio.sleep(self._cfg["poll_ms"] / 1000)
            try:
                await self._speak_next()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"System 2 speak: {type(e).__name__}")

    async def _arrived(self, result: dict[str, Any]) -> None:
        task_id = result["task_id"]
        self._pending.pop(task_id, None)
        if task_id in self._abandoned:
            await self._bus.claim(task_id, self._owner)  # type: ignore[union-attr]
            self._settle(task_id)
            self._s.emit_soon("delegate.discarded", task_id=task_id)
            return
        queued = any(u.result and u.result["task_id"] == task_id for u in self._queue)
        flying = self._flight is not None and self._flight.utterance.result is not None \
            and self._flight.utterance.result["task_id"] == task_id
        if task_id not in self._owned and not queued and not flying:
            self._queue.append(_Utterance(sentences(result["spoken_summary"]), result))  # once, even if republished

    def _check_flight(self) -> None:
        """An utterance that stopped making progress (the TTS never said it) is retried."""
        fl = self._flight
        if fl and time.monotonic() - fl.progress_at > self._cfg["speak_timeout_secs"]:
            self._retry(fl.utterance, "not spoken")

    def _check_overdue(self) -> None:
        """The gateway keeps its own deadline: if no result came (no worker, a lost task), say it failed."""
        limit = self._cfg["deadline_secs"] + self._cfg["deadline_grace_secs"]
        for task_id, at in list(self._pending.items()):
            if time.monotonic() - at > limit:
                del self._pending[task_id]
                self._abandoned.add(task_id)
                self._settle(task_id)
                self._s.emit_soon("delegate.overdue", task_id=task_id)
                self._say(self._line("failed"))

    def _check_slow(self) -> None:
        for task_id, at in self._pending.items():
            if task_id not in self._told_slow and time.monotonic() - at > self._cfg["slow_notice_secs"]:
                self._told_slow.add(task_id)  # once per task: the result still comes, now or by callback
                self._s.emit_soon("delegate.slow", task_id=task_id)
                self._say(self._line("slow"))

    async def _speak_next(self) -> None:
        if not self._idle or not self._queue:
            return
        utterance = self._queue.pop(0)
        flight = self._flight = _InFlight(utterance, len(utterance.sentences), time.monotonic())
        result = utterance.result
        if result is not None and result["task_id"] not in self._owned:
            task_id = result["task_id"]
            try:
                claimed = await self._bus.claim(task_id, self._owner)  # type: ignore[union-attr]
                # A claim whose reply was lost is still ours.
                ours = claimed or await self._bus.owner(task_id) == self._owner  # type: ignore[union-attr]
            except Exception:
                if self._flight is flight:
                    self._flight = None
                    self._queue.insert(0, utterance)  # the bus hiccuped: try again later, no attempt used
                raise
            if not ours:
                if self._flight is flight:
                    self._flight = None  # someone else delivered it
                return
            self._owned.add(task_id)
            if self._flight is not flight:
                return  # interrupted while claiming: it is back in the queue
        for sentence in utterance.sentences:
            await self.push_frame(TTSSpeakFrame(sentence))  # one TTS request per sentence

    async def _hang_up(self) -> None:
        """Not live first, then drain: see the delivery rules in services/agent/bus.py."""
        if self._loop_task:
            await self.cancel_task(self._loop_task)
            self._loop_task = None
        if self._bus is None:
            return
        try:
            # Spoken marks land before the call stops being live, or a sweep could call back what was said.
            await asyncio.gather(*self._settling, return_exceptions=True)
            await self._bus.clear_live(self._s.session_id)
            unread = [r for _, r in await self._bus.results(self._s.session_id, self._after, block_ms=None)
                      if r["task_id"] not in self._abandoned]
            flying = [self._flight.utterance.result] if self._flight and self._flight.utterance.result else []
            queued = [u.result for u in self._queue if u.result is not None]
            for result in flying + queued + self._unspoken + unread:
                # Owner-aware: a result this gateway claimed (even a claim that landed just as it hung up) is
                # handed over; one nobody claimed is claimed for the callback.
                if await self._bus.callback(self._s.session_id, result, self._channel, owner=self._owner):
                    self._s.emit_soon("delegate.callback", task_id=result["task_id"], channel=self._channel)
            self._queue.clear()
            self._flight = None
        except Exception as e:  # the agent's sweep sends anything left here to the callback path
            logger.warning(f"System 2 hang-up drain: {type(e).__name__}")
