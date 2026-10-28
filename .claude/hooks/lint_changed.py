"""PostToolUse hook for Edit|Write|MultiEdit: lint the edited Python file; exit 2 feeds ruff's output back to Claude."""
import importlib.util
import json
import subprocess
import sys

path = json.load(sys.stdin).get("tool_input", {}).get("file_path", "")
# Runs only when the python on PATH has ruff (start Claude Code with .venv activated).
if path.endswith(".py") and importlib.util.find_spec("ruff"):
    out = subprocess.run([sys.executable, "-m", "ruff", "check", "--quiet", path], capture_output=True, text=True)
    if out.returncode:
        print(out.stdout + out.stderr, file=sys.stderr)
        sys.exit(2)
