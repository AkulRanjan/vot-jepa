"""Per-call state shared by the gateway's processors, observer and tool handlers."""
import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from services.consent.store import Consent, now
from services.consent.userdata import AudioStore, EventStore
from services.decision.policy import route
from services.decision.provider import Action, Decision


@dataclass
class Session:
    session_id: str
    consent: Consent | None
    language: str
    events: EventStore
    audio: AudioStore
    policy: Any  # DecisionConfig: thresholds and confirm-required tools
    # Re-reads the user's consent mid-call (gateway: GET /users/{id}/consent); None in tests and replays.
    consent_source: Callable[[str], Awaitable[Consent | None]] | None = None
    turn: int = 0
    transcript: str = ""  # this turn's ASR transcript, "" when the turn had no user message
    notice_done: bool = False  # the recording notice has played in full; nothing is recorded before
    notice_done_at: float = 0.0  # time.monotonic() when it finished
    announce: Callable[[str], None] | None = None  # queues the recording notice (System2Bridge.say_notice)
    # This turn started after the notice had played (set at the user's turn start): only such turns are kept.
    turn_recordable: bool = False
    audio_buffer: bytearray = field(default_factory=bytearray)
    decision: "asyncio.Task[Decision] | None" = None
    _route: tuple[int, Action] | None = None
    # (turn, tool, canonical args) the user was asked to confirm; valid only on the next turn.
    pending_confirmation: tuple[int, str, str] | None = None
    tool_calls: list[dict] = field(default_factory=list)  # every Talker tool call and what happened to it
    _tasks: set[asyncio.Task] = field(default_factory=set)

    @property
    def turn_id(self) -> str:
        return f"t-{self.turn}"

    async def resolve_route(self) -> tuple[Decision, Action]:
        """The routed action for the current turn, computed once; the gate and tool handlers share it."""
        assert self.decision is not None, "no decision started for this turn"
        d = await self.decision
        if self._route is None or self._route[0] != self.turn:
            self._route = (self.turn, route(d, self.policy))
            self.emit_soon("turn.decided", latency_ms={"decision": d.latency_ms}, action=self._route[1],
                           tool=d.tool, tool_confidence=d.tool_confidence, provider=d.provider)
        return d, self._route[1]

    def event(self, name: str, latency_ms: dict[str, float] | None = None, **payload: Any) -> dict:
        return {
            "event": name, "session_id": self.session_id, "turn_id": self.turn_id, "timestamp": now(),
            "consent_id": self.consent.consent_id if self.consent else None, "language": self.language,
            "latency_ms": latency_ms or {}, "payload": payload,
        }

    async def emit(self, name: str, latency_ms: dict[str, float] | None = None, **payload: Any) -> None:
        await self._append(self.event(name, latency_ms, **payload), self.consent)

    def emit_soon(self, name: str, latency_ms: dict[str, float] | None = None, **payload: Any) -> None:
        """Events on the turn's critical path: built now (turn id, timestamp), written in the background."""
        self.background(self._append(self.event(name, latency_ms, **payload), self.consent))

    async def _append(self, event: dict, consent: Consent | None) -> None:
        try:
            await asyncio.to_thread(self.events.append, event, consent)
        except Exception as e:  # events must never break or stall the call
            logger.error(f"event {event['event']} dropped: {type(e).__name__}")

    def background(self, coro: Coroutine[Any, Any, None]) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def flush(self) -> None:
        """Waits for background writes (end of call, replays, tests)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
