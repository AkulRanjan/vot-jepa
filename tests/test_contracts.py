import json
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any, get_args

import pytest
from jsonschema import Draft202012Validator

from services.decision.provider import Action, Decision, DecisionRequest

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
SCHEMA_FILES = sorted(CONTRACTS.rglob("*.json"))


def load(name: str) -> dict[str, Any]:
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


def validator(schema: dict[str, Any], definition: str | None = None) -> Draft202012Validator:
    if definition:
        schema = {"$defs": schema["$defs"], "$ref": f"#/$defs/{definition}"}
    return Draft202012Validator(schema)


def example_cases():
    for path in SCHEMA_FILES:
        schema = json.loads(path.read_text(encoding="utf-8"))
        for definition, sub in [(None, schema), *schema.get("$defs", {}).items()]:
            for i, example in enumerate(sub.get("examples", [])):
                yield pytest.param(schema, definition, example, id=f"{path.name}:{definition or 'root'}:{i}")


@pytest.mark.parametrize("path", SCHEMA_FILES, ids=lambda p: p.name)
def test_schema_is_valid_and_has_examples(path):
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert any(s.get("examples") for s in [schema, *schema.get("$defs", {}).values()])


@pytest.mark.parametrize("schema, definition, example", list(example_cases()))
def test_examples_validate(schema, definition, example):
    validator(schema, definition).validate(example)
    Draft202012Validator(schema).validate(example)  # the root schema accepts it too


EVENT = load("events.schema.json")["examples"][0]
DECISION = load("decision.schema.json")["$defs"]["Decision"]["examples"][0]


@pytest.mark.parametrize(
    "file, definition, payload",
    [
        ("events.schema.json", None, {**EVENT, "payload": {"audio": "UklGRiQAAABXQVZF"}}),
        ("events.schema.json", None, {**EVENT, "payload": {"transcript": "text Maria Lopez"}}),
        ("events.schema.json", None, {**EVENT, "payload": {"raw_text": "text Maria Lopez"}}),
        ("events.schema.json", None, {k: v for k, v in EVENT.items() if k != "consent_id"}),
        ("events.schema.json", None, {**EVENT, "timestamp": "yesterday"}),
        ("decision.schema.json", "Decision", {**DECISION, "tool_confidence": 1.5}),
        ("decision.schema.json", "Decision", {**DECISION, "action": "maybe"}),
        ("tools/send_message.json", None, {"recipient": "Maria", "channel": "sms"}),
    ],
)
def test_bad_payloads_rejected(file, definition, payload):
    assert not validator(load(file), definition).is_valid(payload)


@pytest.mark.parametrize("cls", [DecisionRequest, Decision])
def test_decision_dataclasses_match_schema(cls):
    schema = load("decision.schema.json")["$defs"][cls.__name__]
    no_default = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
    assert {f.name for f in fields(cls)} == set(schema["properties"])
    assert no_default == set(schema["required"])


def test_action_enum_matches_literal():
    assert load("decision.schema.json")["$defs"]["Decision"]["properties"]["action"]["enum"] == list(get_args(Action))


@pytest.mark.parametrize("path", sorted((CONTRACTS / "tools").glob("*.json")), ids=lambda p: p.name)
def test_tool_contract_marks_confirmation_and_free_text(path):
    tool = json.loads(path.read_text(encoding="utf-8"))
    assert tool["title"] == path.stem
    assert isinstance(tool.get("x-requires-confirmation"), bool)
    for name, prop in tool["properties"].items():
        assert isinstance(prop.get("x-free-text"), bool), name
