# services/decision/provider.py
from dataclasses import dataclass, field
from typing import Literal, Protocol

Action = Literal["act", "confirm", "clarify", "delegate", "ignore"]

@dataclass(frozen=True)
class DecisionRequest:
    session_id: str
    turn_id: str
    transcript: str                    # latest ASR text for this turn, PII-redacted for vendors
    language: str                      # BCP-47, from the listen heads
    audio_cues: dict[str, float]       # e.g. {"turn_end": p, "frustration": p}
    tool_names: tuple[str, ...]        # allow-listed tools for this tenant
    history: tuple[str, ...] = ()      # last N turns, redacted

@dataclass(frozen=True)
class Decision:
    tool: str | None                   # one of tool_names, or None
    tool_confidence: float             # calibrated probability, 0..1
    action: Action
    action_confidence: float
    needs_system2: bool
    provider: str                      # "open" | "fallback" | ...
    latency_ms: float
    raw: dict = field(default_factory=dict)  # provider payload, logged, never acted on

class DecisionProvider(Protocol):
    name: str
    async def decide(self, req: DecisionRequest, timeout_ms: int) -> Decision: ...
