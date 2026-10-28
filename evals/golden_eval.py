"""Golden-set eval: replays every golden clip through the real pipeline, scores each language slice, and checks
evals/gates.yaml against the production report. Needs the model servers. Run: make eval-golden

data/golden/manifest.jsonl has one clip per line:
  {"id", "audio" (path under data/golden), "language" (BCP-47), "accent", "channel", "transcript",
   "action" (act|confirm|clarify|delegate|ignore), "tool" (or null), "arguments" ({} if none)}
Promote a report by copying it to evals/reports/production.json (humans only).
"""
import argparse
import asyncio
import json
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from evals.metrics.calibration import expected_calibration_error
from evals.metrics.latency import summarize
from evals.metrics.tool_match import argument_accuracy, exact_match
from evals.metrics.wer import NORMALIZER_VERSION, error_rate
from evals.overlap import golden_items, training_overlap
from services.decision import settings as decision_settings
from services.gateway.bot import CFG as GATEWAY
from services.gateway.replay import replay
from services.talker.client import CONFIG as TALKER

ROOT = Path(__file__).resolve().parents[1]
NO_CALL: dict[str, Any] = {"tool": None, "arguments": {}, "status": None}


def mean(values: Iterable[float | bool]) -> float | None:
    v = [float(x) for x in values]
    return sum(v) / len(v) if v else None


def score_language(lang: str, pairs: list[tuple[dict, dict]], confirm_required: frozenset[str]) -> dict[str, Any]:
    def first_call(r: dict) -> dict:
        return r["tool_calls"][0] if r["tool_calls"] else NO_CALL

    def decided(r: dict) -> dict | None:
        return next((e["payload"] for e in r["events"] if e["event"] == "turn.decided"), None)

    with_tool = [(it, r) for it, r in pairs if it["tool"]]
    calibration = [(d["tool_confidence"], d["tool"] == it["tool"]) for it, r in pairs if (d := decided(r))]
    stages: dict[str, list[float]] = defaultdict(list)
    for _, r in pairs:
        for turn in r["latency_ms"][:1]:
            for stage, ms in turn.items():
                stages[stage].append(ms)
    return {
        "n": len(pairs),
        "wer": error_rate([it["transcript"] for it, _ in pairs], [r["transcript"] for _, r in pairs], lang),
        "tool_exact_match": mean(exact_match(it["tool"], it["arguments"], first_call(r)["tool"],
                                             first_call(r)["arguments"]) for it, r in with_tool),
        "argument_accuracy": mean(argument_accuracy(it["arguments"], first_call(r)["arguments"])
                                  for it, r in with_tool),
        # Acting on TV, noise or side talk: any tool call or any reply on a clip whose right action is ignore.
        "false_action_rate": mean(bool(r["tool_calls"]) or bool(r["spoken"].strip())
                                  for it, r in pairs if it["action"] == "ignore"),
        # One turn per clip, so a confirm-required tool that ran at all ran unconfirmed.
        "confirm_required_tools_confirmed": mean(
            all(c["status"] != "done" for c in r["tool_calls"] if c["tool"] in confirm_required)
            for it, r in pairs if it["tool"] in confirm_required),
        "ece": expected_calibration_error([c for c, _ in calibration], [ok for _, ok in calibration])
        if calibration else None,
        "latency_ms": summarize(dict(stages)),
    }


def gate_failures(report: dict, production: dict | None, gates: dict) -> list[str]:
    out = []
    if report["golden_in_training_overlap"] > gates["hard"]["golden_in_training_overlap"]:
        out.append(f"golden clips found in training manifests: {report['golden_in_training_overlap']}")
    reg = gates["per_language_max_regression"]
    for lang, m in report["languages"].items():
        confirmed = m["confirm_required_tools_confirmed"]
        if confirmed is not None and confirmed < gates["hard"]["confirm_required_tools_confirmed"]:
            out.append(f"{lang}: confirm-required tools confirmed {confirmed:.3f}")
        if m["ece"] is not None and m["ece"] > gates["calibration"]["max_ece"]:
            out.append(f"{lang}: ECE {m['ece']:.3f} > {gates['calibration']['max_ece']}")
        p95 = m["latency_ms"].get("end_to_end", {}).get("p95")
        if p95 is not None and p95 > gates["latency_ms"]["p95_end_to_end"]:
            out.append(f"{lang}: p95 end-to-end {p95:.0f} ms > {gates['latency_ms']['p95_end_to_end']}")
        prod = (production or {}).get("languages", {}).get(lang)
        if not prod:
            continue
        # Regressions are absolute differences in each metric's own units (WER 0.02 = 2 points).
        for metric, worse in (("wer", 1), ("tool_exact_match", -1), ("false_action_rate", 1)):
            now, before = m[metric], prod.get(metric)
            if now is not None and before is not None and (now - before) * worse > reg[metric]:
                out.append(f"{lang}: {metric} {m[metric]:.3f} vs production {prod[metric]:.3f}")
    return out


async def run(manifest: Path) -> dict:
    golden_dir = manifest.parent
    items = golden_items(manifest)
    if not items:
        raise SystemExit(f"{manifest} has no clips")
    results = []
    for it in items:
        with tempfile.TemporaryDirectory() as var:
            results.append(await replay(golden_dir / it["audio"], Path(var)))
    by_lang: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for it, r in zip(items, results, strict=True):
        by_lang[it["language"].split("-")[0]].append((it, r))
    confirm = decision_settings.load().confirm_required_tools
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "normalizer_version": NORMALIZER_VERSION,
        "models": {"talker": TALKER["model"], "asr": GATEWAY["endpoints"]["asr_model"],
                   "decision": decision_settings.load().open["model"]},
        "golden_in_training_overlap": training_overlap(golden_dir, items),
        "languages": {lang: score_language(lang, pairs, confirm) for lang, pairs in sorted(by_lang.items())},
        "clips": [{"id": it["id"], **{k: r[k] for k in ("transcript", "spoken", "tool_calls", "latency_ms")}}
                  for it, r in zip(items, results, strict=True)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/golden/manifest.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "evals/reports")
    args = ap.parse_args()
    report = asyncio.run(run(args.manifest))
    prod_path = ROOT / "evals/reports/production.json"
    production = json.loads(prod_path.read_text("utf-8")) if prod_path.exists() else None
    gates = yaml.safe_load((ROOT / "evals/gates.yaml").read_text("utf-8"))
    report["baseline"] = production is None
    report["gate_failures"] = failures = gate_failures(report, production, gates)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{report['created'].replace(':', '')}.json"
    path.write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps({k: report[k] for k in ("languages", "gate_failures", "baseline")}, indent=2))
    print(f"report: {path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
