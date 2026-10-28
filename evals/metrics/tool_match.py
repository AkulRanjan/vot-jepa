from typing import Any

from evals.metrics.wer import normalize


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return normalize(a) == normalize(b)
    return a == b


def exact_match(ref_tool: str | None, ref_args: dict, hyp_tool: str | None, hyp_args: dict) -> bool:
    """Same tool and every argument equal (strings compared after the shared normalizer); no extra arguments."""
    return ref_tool == hyp_tool and ref_args.keys() == hyp_args.keys() and all(
        _same(v, hyp_args[k]) for k, v in ref_args.items())


def argument_accuracy(ref_args: dict, hyp_args: dict) -> float:
    if not ref_args:
        return 1.0
    return sum(k in hyp_args and _same(v, hyp_args[k]) for k, v in ref_args.items()) / len(ref_args)
