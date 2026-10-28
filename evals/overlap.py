"""Golden/training overlap check, shared by evals/golden_eval.py and the git pre-commit hook. Kept free of pipeline
imports so the hook stays fast."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def golden_items(manifest: Path) -> list[dict]:
    return [json.loads(line) for line in manifest.read_text("utf-8").splitlines() if line.strip()]


def training_overlap(golden_dir: Path, items: list[dict], manifests: Path = ROOT / "data/manifests") -> int:
    """Golden clips whose audio hash appears in any training manifest (rows carry `sha256`; Phase 3 builds them)."""
    golden = {hashlib.sha256((golden_dir / it["audio"]).read_bytes()).hexdigest() for it in items}
    rows = (json.loads(line) for m in manifests.rglob("*.jsonl")
            for line in m.read_text("utf-8").splitlines() if line.strip())
    return sum(row.get("sha256") in golden for row in rows)
