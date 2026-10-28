import asyncio
import time

from loguru import logger

from services.decision.provider import Decision, DecisionProvider, DecisionRequest


def check(d: Decision, req: DecisionRequest) -> Decision:
    if d.tool is not None and d.tool not in req.tool_names:
        raise ValueError(f"tool {d.tool!r} is not allow-listed for this tenant")
    if not (0 <= d.tool_confidence <= 1 and 0 <= d.action_confidence <= 1):
        raise ValueError("confidence outside 0..1")
    return d


async def with_timeout_fallback(provider: DecisionProvider, req: DecisionRequest, timeout_ms: int) -> Decision:
    """On timeout, error or an invalid decision, answer `clarify` so a slow provider never stalls the call."""
    start = time.perf_counter()
    try:
        return check(await asyncio.wait_for(provider.decide(req, timeout_ms), timeout_ms / 1000), req)
    except Exception as e:  # CancelledError is a BaseException and still propagates
        logger.warning(f"decision provider {provider.name} failed for turn {req.turn_id}: {type(e).__name__}: {e}")
        return Decision(
            tool=None, tool_confidence=0.0, action="clarify", action_confidence=0.0, needs_system2=False,
            provider="fallback", latency_ms=(time.perf_counter() - start) * 1000,
            raw={"failed_provider": provider.name, "error": type(e).__name__},
        )
