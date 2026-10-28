"""PreToolUse hook for Bash|PowerShell: exit 2 blocks the command and shows stderr to Claude."""
import json
import posixpath
import re
import shlex
import sys

from secret_patterns import find_secret

RULES = [
    (re.compile(r"\bgit\b.*\bpush\b.*\s(--force(-with-lease)?|-f)\b"), "git push --force is not allowed"),
    # shortcut: blocks reset --hard on every branch, not only shared ones; check the branch if it gets in the way
    (re.compile(r"\bgit\b.*\breset\b.*\s--hard\b"), "git reset --hard is not allowed; use checkpoints/rewind"),
    (re.compile(r"\bdvc\s+gc\b"), "dvc gc deletes cached data versions; a human runs it"),
]
PROTECTED = re.compile(r"data/golden|data/raw|evals/gates\.yaml", re.I)
WRITE_OP = re.compile(
    r">|\b(rm|mv|cp|tee|truncate|dd|chmod|remove-item|move-item|copy-item|set-content|add-content|out-file)\b"
    r"|\bsed\s+-i|\bdvc\s+(remove|gc)\b",
    re.I,
)


def rm_rf_outside_tmp(cmd: str) -> bool:
    for seg in re.split(r"&&|\|\||[;|\n]", cmd):
        try:
            toks = shlex.split(seg)
        except ValueError:
            toks = seg.split()
        for i, tok in enumerate(toks):
            if tok.rsplit("/", 1)[-1].lower() not in ("rm", "remove-item"):
                continue
            args = toks[i + 1:]
            # covers -rf, -r -f, --recursive --force and PowerShell's -Recurse -Force
            flags = "".join(a.lstrip("-").lower() for a in args if a.startswith("-"))
            targets = [a for a in args if not a.startswith("-")]
            if "r" in flags and "f" in flags and any(not posixpath.normpath(t).startswith("/tmp/") for t in targets):
                return True
    return False


def reason(cmd: str) -> str | None:
    if rm_rf_outside_tmp(cmd):
        return "rm -rf outside /tmp is not allowed"
    for rule, why in RULES:
        if rule.search(cmd):
            return why
    slashed = cmd.replace("\\", "/")
    if PROTECTED.search(slashed) and WRITE_OP.search(slashed):
        return "data/golden, data/raw and evals/gates.yaml are human-only; reading them is fine, writing is not"
    if hit := find_secret(cmd):
        return f"command contains a key pattern ({hit})"
    return None


if __name__ == "__main__":
    command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    if why := reason(command):
        print(f"Blocked by .claude/hooks/block_dangerous_bash.py: {why}", file=sys.stderr)
        sys.exit(2)
