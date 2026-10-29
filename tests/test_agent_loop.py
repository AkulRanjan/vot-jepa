"""The System 2 loop with a scripted brain (unit tests; tests/integration runs a real brain)."""
import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from services.agent.brains import AnthropicBrain, OpenAICompatBrain, Reply, ToolCall, ToolResult, Turn
from services.agent.loop import Agent, load_skills
from services.agent.sandbox import RunResult
from services.agent.tools import Toolbox
from services.agent.worker import CFG, RESULT

FUTURE = (datetime.now(UTC) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")


def task(**kw):
    base = {"task_id": "d-1", "session_id": "s-1", "turn_id": "t-3", "goal": "What is 12% of 250?", "slots": {},
            "language": "en-US", "deadline": FUTURE, "callback_channel": "push"}
    return {**base, **kw}


class Scripted:
    """Plays back replies; records what the loop sent."""
    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    async def step(self, system, transcript, tools):
        self.seen.append((system, [*transcript], [t.name for t in tools]))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def call(tool, **args):
    return ToolCall(f"c-{tool}", tool, args)


def reply(*calls, text=""):
    return Reply(text, list(calls), "tool_use" if calls else "end_turn")


class FakeSandbox:
    def __init__(self, result: RunResult | None = None):
        self.result = result or RunResult(0, "30.0\n", "", False)
        self.code: list[str] = []

    async def run(self, code):
        self.code.append(code)
        return self.result


def agent(brain, sandbox=None, **cfg):
    return Agent({**CFG, **cfg}, brain, Toolbox(CFG, sandbox=sandbox or FakeSandbox()))


FINISH = call("finish", status="succeeded", spoken_summary="Twelve percent of 250 is 30.", result={"answer": 30})


def run(a, t=None):
    return asyncio.run(a.run(t or task()))


def test_compute_task_runs_code_in_the_sandbox_and_finishes():
    sandbox = FakeSandbox()
    brain = Scripted(reply(call("choose_skill", name="compute")), reply(call("run_python", code="print(250*0.12)")),
                     reply(FINISH))
    result = run(agent(brain, sandbox))
    assert RESULT.is_valid(result), list(RESULT.iter_errors(result))
    assert result["status"] == "succeeded" and result["spoken_summary"] == "Twelve percent of 250 is 30."
    assert result["result"] == {"answer": 30, "task_type": "compute", "steps": 3, "brain": "scripted"}
    assert sandbox.code == ["print(250*0.12)"]
    # The tool list never changes during a task: the prompt prefix stays cacheable.
    assert len({tuple(tools) for _, _, tools in brain.seen}) == 1


def tool_results(brain) -> list[ToolResult]:
    return [r for _, transcript, _ in brain.seen for t in transcript if t.role == "tool" for r in t.results]


@pytest.mark.parametrize("calls, error", [
    ([call("run_python", code="1")], "choose_skill first"),
    ([call("choose_skill", name="lookup"), call("run_python", code="1")], "not available in the lookup skill"),
    ([call("choose_skill", name="astrology")], "is not one of"),
    ([call("finish", status="succeeded", spoken_summary="Done.", result={})], "choose a skill"),
    ([call("finish", status="failed", spoken_summary="", result={})], "should be non-empty"),
    ([call("finish", status="failed", spoken_summary="x" * 401, result={})], "is too long"),
    ([call("choose_skill", name="compute"), call("run_python", code=12)], "is not of type 'string'"),
    ([call("choose_skill", name="compute"), call("run_python", code="1", extra=True)], "Additional properties"),
    ([call("summon")], "unknown tool"),
    ([ToolCall("c-x", "run_python", None)], "JSON object"),
])
def test_disallowed_or_invalid_calls_come_back_as_errors(calls, error):
    brain = Scripted(reply(*calls), reply(call("choose_skill", name="compute")), reply(FINISH))
    result = run(agent(brain))
    assert result["status"] == "succeeded"
    errors = [r.content for r in tool_results(brain) if r.is_error]
    assert any(error in e for e in errors), errors


def test_draft_skill_has_no_tools_and_lookup_cannot_run_code():
    skills = load_skills()
    assert skills["draft"].tools == () and skills["lookup"].tools == ("web_search", "read_page")
    assert set(skills) == {"compute", "lookup", "draft"}


def test_a_reply_without_tool_calls_is_nudged():
    brain = Scripted(reply(text="Let me think."), reply(call("choose_skill", name="compute")), reply(FINISH))
    assert run(agent(brain))["status"] == "succeeded"
    assert any(t.role == "user" and "finish" in t.text for t in brain.seen[1][1])


def test_step_budget_ends_in_a_failure_the_caller_can_hear():
    brain = Scripted(*[reply(call("choose_skill", name="compute"))] * 3)
    result = run(agent(brain, max_steps=3, budget_warning_step=2), task(language="es-US"))
    assert result["status"] == "failed" and result["result"]["error"] == "step budget"
    assert result["spoken_summary"] == CFG["failure_lines"]["es"]
    assert any("call finish now" in r.content for r in tool_results(brain))  # the budget note


def test_deadline_and_brain_errors_fail_cleanly():
    past = (datetime.now(UTC) - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert run(agent(Scripted(reply(FINISH))), task(deadline=past))["result"]["error"] == "deadline"
    failed = run(agent(Scripted(ConnectionError("api down"))))
    assert failed["status"] == "failed" and failed["result"]["error"] == "ConnectionError"
    assert RESULT.is_valid(failed)


def test_failed_program_is_reported_to_the_brain():
    sandbox = FakeSandbox(RunResult(1, "", "ZeroDivisionError: division by zero", False))
    brain = Scripted(reply(call("choose_skill", name="compute")), reply(call("run_python", code="1/0")),
                     reply(FINISH))
    run(agent(brain, sandbox))
    assert any(r.is_error and "ZeroDivisionError" in r.content for r in tool_results(brain))


def test_tool_output_is_bounded():
    sandbox = FakeSandbox(RunResult(0, "x" * 50_000, "", False))
    brain = Scripted(reply(call("choose_skill", name="compute")), reply(call("run_python", code="...")), reply(FINISH))
    run(agent(brain, sandbox))
    assert max(len(r.content) for r in tool_results(brain)) < CFG["tool_result_max_chars"] + 100


def test_system_prompt_lists_skills_and_the_call_language_but_not_skill_bodies():
    brain = Scripted(reply(call("choose_skill", name="compute")), reply(FINISH))
    run(agent(brain), task(language="es-US"))
    system = brain.seen[0][0]
    assert "es-US" in system and "- compute:" in system and "Restate the numbers" not in system


# --- provider message formats ---

TRANSCRIPT = [Turn("user", "Task: x"), Turn("assistant", "ok", [ToolCall("c1", "run_python", {"code": "1"})]),
              Turn("tool", results=[ToolResult("c1", "1", False)])]


def test_anthropic_message_format():
    assert AnthropicBrain.messages(TRANSCRIPT) == [
        {"role": "user", "content": "Task: x"},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                          {"type": "tool_use", "id": "c1", "name": "run_python",
                                           "input": {"code": "1"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "1",
                                      "is_error": False}]},
    ]


def test_openai_compat_message_format():
    assert OpenAICompatBrain.messages("sys", TRANSCRIPT) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Task: x"},
        {"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": '{"code": "1"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "1"},
    ]


def test_brains_parse_provider_replies():
    blocks = [SimpleNamespace(type="text", text="Sure."),
              SimpleNamespace(type="tool_use", id="t1", name="choose_skill", input={"name": "compute"})]
    anthropic = SimpleNamespace(messages=SimpleNamespace(create=None))

    async def create_message(**kw):
        anthropic.kw = kw
        return SimpleNamespace(content=blocks, stop_reason="tool_use")
    anthropic.messages.create = create_message
    brain = AnthropicBrain(CFG["brain"]["anthropic"], client=anthropic)
    r = asyncio.run(brain.step("sys", TRANSCRIPT, Toolbox(CFG, sandbox=FakeSandbox()).specs))
    assert r == Reply("Sure.", [ToolCall("t1", "choose_skill", {"name": "compute"})], "tool_use")
    assert anthropic.kw["model"] == CFG["brain"]["anthropic"]["model"] and anthropic.kw["system"] == "sys"

    message = SimpleNamespace(content=None, tool_calls=[
        SimpleNamespace(id="t2", function=SimpleNamespace(name="finish", arguments="not json"))])
    openai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=None)))

    async def create_chat(**kw):
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")])
    openai.chat.completions.create = create_chat
    shared = CFG["brain"]["openai_compat"]
    compat = OpenAICompatBrain("hermes-4-14b", shared["hermes-4-14b"], shared, client=openai)
    assert asyncio.run(compat.step("sys", TRANSCRIPT, [])) == Reply("", [ToolCall("t2", "finish", None)],
                                                                    "tool_calls")


def test_results_and_tasks_match_the_contract():
    schema = json.loads(open("contracts/delegate.schema.json", encoding="utf-8").read())
    task_validator = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/DelegateTask"})
    assert task_validator.is_valid(task())


def test_a_tool_that_crashes_costs_one_step_not_the_task():
    class Broken(FakeSandbox):
        async def run(self, code):
            raise AttributeError("boom")

    brain = Scripted(reply(call("choose_skill", name="compute")), reply(call("run_python", code="1")), reply(FINISH))
    assert run(agent(brain, Broken()))["status"] == "succeeded"
    assert any(r.is_error and "AttributeError" in r.content for r in tool_results(brain))


def test_a_bad_deadline_is_a_failed_result_not_an_exception():
    result = run(agent(Scripted(reply(FINISH))), task(deadline="2026-02-30T00:00:00Z"))
    assert result["status"] == "failed" and RESULT.is_valid(result)


def test_an_empty_reply_is_never_an_empty_assistant_turn():
    assert AnthropicBrain.messages([Turn("assistant")]) == [
        {"role": "assistant", "content": [{"type": "text", "text": "(no reply)"}]}]


def test_finish_must_come_alone_so_the_brain_sees_its_other_results():
    sandbox = FakeSandbox(RunResult(1, "", "ZeroDivisionError", False))
    brain = Scripted(reply(call("choose_skill", name="compute")),
                     reply(call("run_python", code="1/0"), FINISH),  # finishing without seeing the crash
                     reply(FINISH))
    result = run(agent(brain, sandbox))
    assert result["result"]["steps"] == 3  # the mixed finish was refused
    assert any(r.is_error and "finish alone" in r.content for r in tool_results(brain))
