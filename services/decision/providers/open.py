"""Open decision provider: two constrained-choice questions to an LLM on vLLM, asked in parallel.

Confidence is the probability of the generated choice tokens, then temperature-scaled. Checked in the vLLM 0.31.0
source: `structured_outputs` is a chat-completions request field, and the grammar bitmask is applied to the logits
before the sampler computes logprobs (v1/worker/gpu/model_runner.py), so with the default logprobs_mode the
probability is over the allowed choices only.
"""
import asyncio
import json
import math
import os
import time
from typing import Any

from openai import AsyncOpenAI

from services.decision.provider import Action, Decision, DecisionRequest
from services.decision.settings import tool_contracts

ROUTES: dict[str, Action] = {"respond": "act", "delegate": "delegate", "ignore": "ignore"}
NO_TOOL = "none"


def scale(p: float, temperature: float) -> float:
    """Temperature scaling of a confidence: sigmoid(logit(p) / T). T = 1 leaves p unchanged."""
    p = min(max(p, 1e-6), 1 - 1e-6)
    return 1 / (1 + math.exp(-math.log(p / (1 - p)) / temperature))


class OpenDecisionProvider:
    name = "open"

    def __init__(self, cfg: dict[str, Any], client: AsyncOpenAI | None = None):
        self.cfg = cfg
        self.client = client or AsyncOpenAI(base_url=cfg["base_url"], api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))
        self.descriptions = {name: t.get("description", "") for name, t in tool_contracts().items()}

    async def _choose(self, system: str, turn: str, choices: list[str], timeout_s: float) -> tuple[str, float]:
        r = await self.client.chat.completions.create(
            model=self.cfg["model"],
            messages=[{"role": "system", "content": system}, {"role": "user", "content": turn}],
            temperature=0,
            max_tokens=self.cfg["max_tokens"],
            logprobs=True,
            extra_body={"structured_outputs": {"choice": choices}},
            timeout=timeout_s,
        )
        choice = r.choices[0]
        answer = (choice.message.content or "").strip()
        if answer not in choices:
            raise ValueError(f"model answered {answer!r}, not one of {choices}")
        tokens = choice.logprobs.content if choice.logprobs and choice.logprobs.content else None
        if not tokens:
            raise ValueError("server returned no logprobs; confidence would be made up")
        return answer, math.exp(sum(t.logprob for t in tokens))

    def _turn(self, req: DecisionRequest) -> str:
        return "\n".join([
            f"Language: {req.language}",
            f"Audio cues: {json.dumps(req.audio_cues)}",
            "Recent turns: " + (" | ".join(req.history) or "none"),
            f"Latest turn: {req.transcript}",
        ])

    async def decide(self, req: DecisionRequest, timeout_ms: int) -> Decision:
        start = time.perf_counter()
        turn, timeout_s = self._turn(req), timeout_ms / 1000
        tools = "\n".join(f"- {n}: {self.descriptions.get(n, '')}" for n in req.tool_names)
        (tool, p_tool), (route, p_route) = await asyncio.gather(
            self._choose(self.cfg["tool_prompt"].format(tools=tools), turn, [*req.tool_names, NO_TOOL], timeout_s),
            self._choose(self.cfg["route_prompt"], turn, list(ROUTES), timeout_s),
        )
        t = self.cfg["calibration_temperature"]
        return Decision(
            tool=None if tool == NO_TOOL else tool,
            tool_confidence=scale(p_tool, t),
            action=ROUTES[route],
            action_confidence=scale(p_route, t),
            needs_system2=route == "delegate",
            provider=self.name,
            latency_ms=(time.perf_counter() - start) * 1000,
            raw={"tool_answer": tool, "route_answer": route, "p_tool": p_tool, "p_route": p_route},
        )
