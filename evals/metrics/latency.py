import math


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100): always a value that was actually measured."""
    if not values:
        return math.nan
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def summarize(per_stage: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    return {stage: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)} for stage, v in per_stage.items()}
