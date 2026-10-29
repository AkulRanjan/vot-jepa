"""Per-turn stage latencies, end of user speech -> first reply audio (budget: docs/playbook.md "Latency budget")."""
from pipecat.frames.frames import (
    LLMTextFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

from services.gateway.session import Session


def stages(t: dict[str, float]) -> dict[str, float]:
    out = {"turn_end": t["turn_end"] - t["speech_end"], "end_to_end": t["first_audio"] - t["speech_end"]}
    if "first_token" in t:
        out["talker_first_token"] = t["first_token"] - t["turn_end"]
        out["tts_first_audio"] = t["first_audio"] - t["first_token"]
    return out


class LatencyProbe(BaseObserver):
    def __init__(self, session: Session, **kwargs):
        super().__init__(observe_every_push=False, **kwargs)
        self._s = session
        self._t: dict[str, float] = {}
        self.turns: list[dict[str, float]] = []

    async def on_push_frame(self, data: FramePushed):
        f, t = data.frame, data.timestamp / 1e6  # pipeline clock, ns -> ms
        if isinstance(f, VADUserStartedSpeakingFrame):
            self._t = {}
        elif isinstance(f, VADUserStoppedSpeakingFrame):
            # The last pause before the turn ends is the end of speech; VAD reports it stop_secs late.
            self._t = {"speech_end": t - f.stop_secs * 1000}
        elif isinstance(f, UserStoppedSpeakingFrame) and "speech_end" in self._t:
            self._t.setdefault("turn_end", t)
        elif isinstance(f, LLMTextFrame) and "turn_end" in self._t:
            self._t.setdefault("first_token", t)
        elif isinstance(f, TTSAudioRawFrame) and "turn_end" in self._t and "first_audio" not in self._t:
            self._t["first_audio"] = t
            measured = stages(self._t)
            d = self._s.decision
            if d is not None and d.done() and not d.cancelled() and d.exception() is None:
                measured["decision"] = d.result().latency_ms  # gateway round trip (processors.timed_decision)
            self.turns.append(measured)
            self._s.emit_soon("turn.latency", latency_ms=measured)
