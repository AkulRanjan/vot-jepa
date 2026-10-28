"""Git pre-commit hook (playbook, Hooks): blocks staged files containing a key pattern, and any commit while a golden
clip's hash appears in a training manifest. Installed with: git config core.hooksPath .githooks"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / ".claude/hooks"), str(ROOT)]

from secret_patterns import find_secret  # noqa: E402

from evals.overlap import golden_items, training_overlap  # noqa: E402


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout  # git runs hooks at the repo root


def problems() -> list[str]:
    out = []
    for path in filter(None, git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode().split("\0")):
        if hit := find_secret(git("show", f":{path}").decode("utf-8", "ignore")):
            out.append(f"{path}: key pattern {hit}")
    manifest = ROOT / "data/golden/manifest.jsonl"
    if manifest.exists() and (n := training_overlap(manifest.parent, golden_items(manifest))):
        out.append(f"{n} golden clip(s) appear in data/manifests")
    return out


if __name__ == "__main__":
    found = problems()
    for p in found:
        print(f"pre-commit: {p}", file=sys.stderr)
    sys.exit(1 if found else 0)
