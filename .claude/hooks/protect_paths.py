"""PreToolUse hook for Edit|Write|MultiEdit|NotebookEdit: exit 2 blocks the call and shows stderr to Claude."""
import json
import os
import sys
from pathlib import Path

from secret_patterns import find_secret

ROOT = Path(__file__).resolve().parents[2]
PROTECTED_DIRS = ("data/golden/", "data/raw/")
PROTECTED_FILES = ("evals/gates.yaml",)
SECRET_FILE_SUFFIXES = (".pem", ".key", ".p12", ".pfx")


def rel_to_root(path: str) -> str:
    rel = os.path.relpath(os.path.normcase(os.path.abspath(path)), os.path.normcase(str(ROOT)))
    return rel.replace("\\", "/")


def reason(tool_input: dict) -> str | None:
    path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    rel = rel_to_root(path) if path else ""
    name = rel.rsplit("/", 1)[-1]
    if rel in PROTECTED_FILES or rel.startswith(PROTECTED_DIRS):
        return f"{rel} is human-owned (CLAUDE.md hard rules). Ask a human to change it."
    if name == ".env" or (name.startswith(".env.") and name != ".env.example") or name.endswith(SECRET_FILE_SUFFIXES):
        return f"{rel} looks like a secrets file. Secrets live in the secrets manager."
    if hit := find_secret(json.dumps(tool_input)):
        return f"content contains a key pattern ({hit}). Never write credentials into the repo."
    return None


if __name__ == "__main__":
    event = json.load(sys.stdin)
    if why := reason(event.get("tool_input", {})):
        print(f"Blocked by .claude/hooks/protect_paths.py: {why}", file=sys.stderr)
        sys.exit(2)
