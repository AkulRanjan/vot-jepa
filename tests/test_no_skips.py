import re
from pathlib import Path

SKIP = re.compile(r"pytest\.(skip|xfail|importorskip)\(|@pytest\.mark\.(skip|skipif|xfail)\b")


def test_no_skip_or_xfail_markers():
    """Skipping tests to go green is a known failure mode (docs/playbook.md); fix the failure instead."""
    here = Path(__file__)
    offenders = [
        f"{path.name}:{n}"
        for path in here.parent.rglob("*.py")
        if path != here
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if SKIP.search(line)
    ]
    assert not offenders
