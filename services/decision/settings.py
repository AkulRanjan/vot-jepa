"""Loads services/decision/config.yaml; the confirm-required tools come from the tool contracts, not config."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DecisionConfig:
    provider: str
    shadow_provider: str | None
    timeout_ms: int
    provider_timeout_ms: int
    act_threshold: float
    confirm_threshold: float
    ignore_threshold: float
    delegate_threshold: float
    confirm_required_tools: frozenset[str]
    open: dict[str, Any]
    jev: dict[str, Any]


def tool_contracts() -> dict[str, dict[str, Any]]:
    return {p.stem: json.loads(p.read_text("utf-8")) for p in sorted((ROOT / "contracts/tools").glob("*.json"))}


def load(path: Path = ROOT / "services/decision/config.yaml") -> DecisionConfig:
    raw = yaml.safe_load(path.read_text("utf-8"))["decision"]
    confirm = frozenset(name for name, t in tool_contracts().items() if t["x-requires-confirmation"])
    return DecisionConfig(confirm_required_tools=confirm, **raw)
