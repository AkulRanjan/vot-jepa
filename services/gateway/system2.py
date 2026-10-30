"""System 2 at the gateway, and everything the gateway itself says between turns (the recording notice, System 2
results, its own lines). A delegate turn becomes a DelegateTask on the bus and the call carries on; results are
spoken between turns, never over the user, the bot or a reply on its way (hermes-agent's pattern: completions
surface as a new turn, never mid-turn). Results for a call that ended go to the callback path
(services/agent/bus.py has the delivery rules).

    ... DecisionGate -> System2Bridge -> TTS -> ... -> output transport -> PlaybackProbe -> assistant aggregator

Knowing when something has been *played* (not just sent to the TTS): after an utterance's sentences the bridge
pushes a PlayedMarker. Pipecat's TTS emits any frame queued after a TTSSpeakFrame only after that frame's audio
(tts_service.py, "queue non-system downstream frames behind the audio contexts"), and the output transport pushes
a queued frame downstream only after writing the audio before it (base_output.py, audio queue task). So when the
probe sees the marker, the audio has gone out. The same markers follow the Talker's replies and the filler line,
so the bridge waits until those have been played, too. Bot-speaking frames only mark runs of audio, so they are
used just to tell that some audio played and to keep a long sentence from timing out.

A result counts as delivered once its marker is back, audio was heard and the TTS reported no error. If the user
interrupts it or the TTS fails, it goes back in the queue (up to max_speak_attempts), and if the call ends first,
to the callback. The gateway claims a result before speaking it (one deliverer per task) and keeps the claim, so
whatever it could not finish it hands to the callback itself.
"""
import asyncio
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    BotSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    DataFrame,
    EndFrame,
    ErrorFrame,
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
class PlayedMarker(DataFrame):
    """System2Bridge -> PlaybackProbe: everything pushed before it has been played. Interruptible, so it is
    dropped with the audio it follows."""
    marker_id: str


class PlaybackProbe(FrameProcessor):
    """Right after the output transport: hands markers back to the bridge and swallows them."""

    def __init__(self, on_played: Callable[[str], None], **kwargs):
        super().__init__(**kwargs)
        self._on_played = on_played

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, PlayedMarker):
            self._on_played(frame.marker_id)
            return
        await self.push_frame(frame, direction)


@dataclass
class _Utterance:
    sentences: list[str]
    result: dict[str, Any] | None = None  # None: one of the gateway's own lines
    notice: bool = False  # the recording notice: uninterruptible, and nothing is recorded until it has played
    attempts: int = 0


@dataclass
class _InFlight:
    utterance: _Utterance
    marker_id: str
    progress_at: float
    heard: bool = False  # some audio played while it was in flight
    failed: bool = False  # the TTS reported an error


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_END.split(text.strip()) if s]


class System2Bridge(FrameProcessor):
    def __init__(self, session: Session, bus: DelegateBus | None, cfg: dict[str, Any], lines: dict[str, dict[str, str]],
                 callback_channel: str, audio_feedback: bool = True, **kwargs):
        """`audio_feedback`: an output transport sends bot-speaking frames (False in replays, which have none)."""
        super().__init__(**kwargs)
        self._s, self._bus, self._cfg, self._lines, self._channel = session, bus, cfg, lines, callback_channel
        self._audio_feedback = audio_feedback
        self._owner = f"gateway:{session.session_id}"
        self._user_speaking = self._bot_speaking = self._responding = self._closing = False
        self._last_activity = time.monotonic()
        self._unplayed: dict[str, float] = {}  # markers after other speech (Talker, filler) -> pushed at
        self._pending: dict[str, float] = {}  # task_id -> submitted at, until its result arrives
        self._abandoned: set[str] = set()  # the caller was told it failed: a late result is neither said nor sent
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

    def _ready_for(self, utterance: _Utterance) -> bool:
        """Nobody is talking and nothing else is on its way to being played; after the user stops, a reply is
        usually being prepared before any frame shows it, hence the quiet window (not for the notice)."""
        busy = self._user_speaking or self._bot_speaking or self._responding or self._flight is not None \
            or bool(self._unplayed)
        quiet = utterance.notice or time.monotonic() - self._last_activity >= self._cfg["quiet_secs"]
        return not busy and quiet

    # --- frames ---

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, DelegateFrame):
            self._s.background(self._submit(frame.goal))
            return  # consumed here
        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            self._loop_task = self.create_task(self._loop(), name="gateway_speech")
            return
        if isinstance(frame, EndFrame | CancelFrame):
            await self._hang_up()
            await self.push_frame(frame, direction)
            return
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, TTSSpeakFrame | LLMFullResponseEndFrame):
            # Other speech (the filler line, the end of a Talker reply): follow it with a marker and wait for it.
            self._observe(frame)
            await self.push_frame(frame, direction)
            marker = PlayedMarker(f"other-{uuid.uuid4().hex}")
            self._unplayed[marker.marker_id] = time.monotonic()
            await self.push_frame(marker)
            return
        self._observe(frame)
        await self.push_frame(frame, direction)

    def _observe(self, frame: Frame) -> None:
        now = time.monotonic()
        fl = self._flight
        if isinstance(frame, UserStartedSpeakingFrame | UserStoppedSpeakingFrame):
            self._user_speaking = isinstance(frame, UserStartedSpeakingFrame)
        elif isinstance(frame, LLMFullResponseStartFrame | LLMFullResponseEndFrame):
            self._responding = isinstance(frame, LLMFullResponseStartFrame)
        elif isinstance(frame, BotStartedSpeakingFrame | BotSpeakingFrame | BotStoppedSpeakingFrame):
            self._bot_speaking = not isinstance(frame, BotStoppedSpeakingFrame)
            if fl and self._bot_speaking:
                fl.heard, fl.progress_at = True, now  # audio is playing: a long sentence is not stuck
        elif isinstance(frame, ErrorFrame):
            if fl:  # an error from the TTS (or the output check) while ours was being said
                fl.failed = True
        elif isinstance(frame, InterruptionFrame):
            self._responding = False  # the reply's end frame may have been flushed with it
            self._unplayed.clear()  # interruptible markers were flushed with the audio they followed
            if fl and not fl.utterance.notice:  # the notice is uninterruptible
                self._retry(fl.utterance, "interrupted")
        elif isinstance(frame, TTSSpeakFrame):
            pass
        else:
            return
        self._last_activity = now

    def played(self, marker_id: str) -> None:
        """PlaybackProbe: the audio before this marker has been played."""
        if self._closing:
            return
        if self._unplayed.pop(marker_id, None) is not None:
            self._last_activity = time.monotonic()
            return
        fl = self._flight
        if fl is None or fl.marker_id != marker_id:
            return  # an utterance already retried or given up
        if fl.failed or (self._audio_feedback and not fl.heard):
            self._retry(fl.utterance, "not spoken")
        else:
            self._finished(fl.utterance)
        self._last_activity = time.monotonic()

    def _finished(self, utterance: _Utterance) -> None:
        self._flight = None
        if utterance.notice:
            self._s.notice_done, self._s.notice_done_at = True, time.monotonic()
            self._s.emit_soon("notice.played")
        elif utterance.result is not None:
            task_id = utterance.result["task_id"]
            self._settle(task_id)
            self._s.emit_soon("delegate.spoken", task_id=task_id, status=utterance.result["status"])

    def _retry(self, utterance: _Utterance, why: str) -> None:
        """Results go back to the front of the queue, up to max_speak_attempts, then wait for the callback. The
        gateway's own lines are not repeated; a notice that did not play means nothing is recorded in this call."""
        self._flight = None
        if utterance.notice:
            self._s.emit_soon("notice.failed", reason=why)
            return
        if utterance.result is None:
            return
        utterance.attempts += 1
        if utterance.attempts < self._cfg["max_speak_attempts"]:
            self._queue.insert(0, utterance)
        else:
            self._unspoken.append(utterance.result)
            self._s.emit_soon("delegate.unspoken", task_id=utterance.result["task_id"], reason=why)

    def say_notice(self, text: str) -> None:
        """The recording notice, first in the queue."""
        self._queue.insert(0, _Utterance(sentences(text), notice=True))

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
        except Exception as e:  # retried at hang-up for abandoned tasks; worst case a duplicate callback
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
            self._say(self._line("unavailable"))
            return
        self._pending[task["task_id"]] = time.monotonic()
        s.emit_soon("delegate.submitted", task_id=task["task_id"])

    # --- the loop: results in, speech out ---

    async def _loop(self) -> None:
        next_refresh = 0.0
        while True:
            # Local checks first: they need no bus, so they still run when Valkey is down.
            self._check_flight()
            self._check_unplayed()
            self._check_overdue()
            self._check_slow()
            if self._bus is not None:
                try:
                    if time.monotonic() >= next_refresh:
                        await self._bus.set_live(self._s.session_id)
                        next_refresh = time.monotonic() + BUS["live_refresh_secs"]
                    got = await self._bus.results(self._s.session_id, self._after, self._cfg["poll_ms"])
                    for mid, result in got:
                        self._after = mid
                        await self._arrived(result)
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # the bus is down: keep the call going, try again shortly
                    logger.warning(f"System 2 results: {type(e).__name__}")
                    await asyncio.sleep(self._cfg["poll_ms"] / 1000)
            else:
                await asyncio.sleep(self._cfg["poll_ms"] / 1000)
            try:
                await self._speak_next()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"gateway speech: {type(e).__name__}")

    async def _arrived(self, result: dict[str, Any]) -> None:
        task_id = result["task_id"]
        self._pending.pop(task_id, None)
        if task_id in self._abandoned:
            await self._bus.claim(task_id, self._owner)  # type: ignore[union-attr]
            self._settle(task_id)
            self._s.emit_soon("delegate.discarded", task_id=task_id)
            return
        queued = any(u.result and u.result["task_id"] == task_id for u in self._queue)
        fl = self._flight
        flying = fl is not None and fl.utterance.result is not None and fl.utterance.result["task_id"] == task_id
        if task_id not in self._owned and not queued and not flying:
            self._queue.append(_Utterance(sentences(result["spoken_summary"]), result))  # once, even if republished

    def _check_flight(self) -> None:
        """An utterance with no audio and no marker for speak_timeout_secs (the TTS is stuck) is retried."""
        fl = self._flight
        if fl and time.monotonic() - fl.progress_at > self._cfg["speak_timeout_secs"]:
            self._retry(fl.utterance, "not spoken")

    def _check_unplayed(self) -> None:
        """A marker that never came back (dropped somewhere) stops blocking the queue after the grace."""
        limit = time.monotonic() - self._cfg["other_speech_grace_secs"]
        for marker_id, at in list(self._unplayed.items()):
            if at < limit:
                del self._unplayed[marker_id]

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
        if not self._queue or not self._ready_for(self._queue[0]):
            return
        utterance = self._queue.pop(0)
        flight = self._flight = _InFlight(utterance, f"own-{uuid.uuid4().hex}", time.monotonic())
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
            speak = TTSSpeakFrame(sentence)  # one TTS request per sentence
            speak.interruptible = not utterance.notice
            await self.push_frame(speak)
        marker = PlayedMarker(flight.marker_id)
        marker.interruptible = not utterance.notice
        await self.push_frame(marker)

    # --- hang-up ---

    async def cleanup(self):
        await super().cleanup()
        if self._loop_task:  # the call was torn down without an End/Cancel reaching this processor
            await self.cancel_task(self._loop_task)
            self._loop_task = None

    async def _hang_up(self) -> None:
        """Not live first, then drain: see the delivery rules in services/agent/bus.py."""
        self._closing = True  # audio still flushing out after this must not mark anything spoken
        if self._loop_task:
            await self.cancel_task(self._loop_task)
            self._loop_task = None
        if self._bus is None:
            return
        try:
            # Spoken and abandoned marks land before the call stops being live, or a sweep could call them back.
            await asyncio.gather(*self._settling, return_exceptions=True)
            for task_id in self._abandoned:
                await self._bus.mark_spoken(task_id)
            await self._bus.clear_live(self._s.session_id)
            unread = [r for _, r in await self._bus.results(self._s.session_id, self._after, block_ms=None)
                      if r["task_id"] not in self._abandoned]
            fl = self._flight
            flying = [fl.utterance.result] if fl and fl.utterance.result else []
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
