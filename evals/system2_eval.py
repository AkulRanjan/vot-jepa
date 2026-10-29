"""System 2 eval (playbook metric "System 2 task success, by task type"). It runs evals/system2/tasks.jsonl through
the real agent (real brain, Docker sandbox, Wikipedia) and reports success per task type and per language.

    python -m evals.system2_eval [--brain anthropic | dots3-note | hermes-4-14b]

Needs Docker, and ANTHROPIC_API_KEY (or the benchmark brain's vLLM server). A task is completed when the agent
says it succeeded and the answer passes the task's check. Success-rate thresholds belong in evals/gates.yaml, which
humans own: this script reports, and the Phase 2 gate here is that every task type completes.
"""
import argparse
import asyncio
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from services.agent.brains import build_brain
from services.agent.loop import Agent
from services.agent.tools import Toolbox
from services.agent.worker import CFG

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "evals/system2/tasks.jsonl"


def plain(text: str) -> str:
    """Casefolded, accents removed, so "García Márquez" matches "garcia marquez"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()


def numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]


def passes(item: dict[str, Any], result: dict[str, Any]) -> bool:
    if result["status"] != "succeeded":
        return False
    expect = item["expect"]
    field = expect.get("result_field")
    # What the caller hears, plus the answer itself: never the code or the sources, which can mention anything.
    text = str(result["result"].get(field, "")) if field else \
        result["spoken_summary"] + " " + json.dumps(result["result"].get("answer", ""), ensure_ascii=False)
    if "number" in expect and not any(abs(n - expect["number"]) <= expect["tolerance"] for n in numbers(text)):
        return False
    return all(any(alt in plain(text) for alt in group) for group in expect.get("contains", []))


def as_task(item: dict[str, Any]) -> dict[str, Any]:
    deadline = datetime.now(UTC) + timedelta(seconds=120)
    return {"task_id": f"eval-{item['id']}", "session_id": "eval", "turn_id": "t-1", "goal": item["goal"],
            "slots": {}, "language": item["language"], "deadline": deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "callback_channel": "push"}


def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return {k: {"n": len(g), "completed": sum(r["completed"] for r in g),
                "success_rate": sum(r["completed"] for r in g) / len(g),
                "chose_the_right_skill": sum(r["task_type"] == r["type"] for r in g) / len(g),
                "mean_steps": sum(r["steps"] or 0 for r in g) / len(g),
                "mean_secs": sum(r["secs"] for r in g) / len(g)} for k, g in sorted(groups.items())}


async def run(items: list[dict[str, Any]], brain_name: str | None = None, parallel: int = 3) -> dict[str, Any]:
    toolbox = Toolbox(CFG)
    brain = build_brain(CFG["brain"], brain_name)
    agent = Agent(CFG, brain, toolbox)
    slots = asyncio.Semaphore(parallel)

    async def one(item: dict[str, Any]) -> dict[str, Any]:
        async with slots:
            t0 = time.monotonic()
            result = await agent.run(as_task(item))
        return {"id": item["id"], "type": item["type"], "language": item["language"],
                "completed": passes(item, result), "status": result["status"],
                "task_type": result["result"].get("task_type"), "steps": result["result"].get("steps"),
                "error": result["result"].get("error"), "secs": round(time.monotonic() - t0, 1),
                "spoken_summary": result["spoken_summary"]}

    try:
        rows = await asyncio.gather(*(one(it) for it in items))
    finally:
        await toolbox.aclose()
    by_type = summarize(rows, "type")
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "brain": brain.name,
            "by_type": by_type, "by_language": summarize(rows, "language"), "tasks": rows,
            "every_type_completed_at_least_once": all(v["completed"] > 0 for v in by_type.values())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", help="anthropic (default: the configured provider) or an openai_compat entry")
    ap.add_argument("--out", type=Path, default=ROOT / "evals/reports")
    args = ap.parse_args()
    items = [json.loads(line) for line in TASKS.read_text("utf-8").splitlines() if line.strip()]
    report = asyncio.run(run(items, args.brain))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"system2-{report['created'].replace(':', '')}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps({k: report[k] for k in ("brain", "by_type", "every_type_completed_at_least_once")}, indent=2))
    print(f"report: {path}")
    return 0 if report["every_type_completed_at_least_once"] else 1


if __name__ == "__main__":
    sys.exit(main())
