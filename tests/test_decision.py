import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from services.decision.policy import route
from services.decision.provider import Decision

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "services/decision/config.yaml").read_text())["decision"]
CFG = SimpleNamespace(act_threshold=0.85, confirm_threshold=0.55, ignore_threshold=0.7, delegate_threshold=0.6,
                      confirm_required_tools={"send_message"})


def decision(**overrides: Any) -> Decision:
    base: dict[str, Any] = dict(
        tool="set_timer", tool_confidence=0.9, action="act", action_confidence=0.9,
        needs_system2=False, provider="open", latency_ms=10.0,
    )
    return Decision(**{**base, **overrides})


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, "act"),
        ({"tool_confidence": 0.85}, "act"),
        ({"tool_confidence": 0.6}, "confirm"),
        ({"tool_confidence": 0.2}, "clarify"),
        ({"needs_system2": True}, "delegate"),
        ({"action": "ignore", "needs_system2": True}, "ignore"),
        ({"action": "ignore", "action_confidence": 0.5}, "act"),  # unsure ignore: answered, not dropped
        ({"needs_system2": True, "action_confidence": 0.4}, "act"),  # unsure delegate: the Talker answers
        ({"action": "ignore", "action_confidence": 0.5, "needs_system2": True}, "act"),
        ({"tool": "send_message", "tool_confidence": 0.99}, "confirm"),
        ({"tool": "send_message", "tool_confidence": 0.2}, "clarify"),
    ],
)
def test_route(overrides, expected):
    assert route(decision(**overrides), CFG) == expected


def test_default_provider_is_open():
    assert CONFIG["provider"] == "open"


def test_no_model_id_floats():
    """Every model id in a service config is fixed: a "-latest" id changes behaviour with no deploy."""
    root = Path(__file__).resolve().parents[1]
    ids = [m for p in root.glob("services/*/config.yaml")
           for m in re.findall(r"^\s*\w*model:\s*(\S+)", p.read_text("utf-8"), re.MULTILINE)]
    assert len(ids) >= 5 and not [m for m in ids if m.lower().endswith("latest")]


def test_thresholds_are_ordered():
    assert 0 < CONFIG["confirm_threshold"] < CONFIG["act_threshold"] <= 1
    assert 0 < CONFIG["ignore_threshold"] <= 1 and 0 < CONFIG["delegate_threshold"] <= 1
