"""The System 2 agent loop: one delegate task in, one DelegateResult out (contracts/delegate.schema.json).

Patterns taken from hermes-agent (read, not vendored; docs/decisions/0004):
  - skills are markdown files with a name and description. Only that index is in the system prompt, and the brain
    loads one skill's instructions with choose_skill (progressive disclosure);
  - the tool list is fixed for the whole task, so the prompt prefix stays cacheable. Per-skill allow-lists are
    enforced when a call is executed, not by changing the list;
  - a step budget, with a "finish now" note on tool results near the end;
  - tool output and errors are bounded before they go back to the brain.
"""
import asyncio
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml
from jsonschema import Draft202012Validator
from loguru import logger

from services.agent.brains import Brain, Reply, ToolCall, ToolResult, ToolSpec, Turn
from services.agent.tools import Toolbox, ToolError

SKILLS_DIR = Path(__file__).with_name("skills")

SYSTEM = """You are the background agent of a voice assistant. The assistant handed you one task from a call and \
told the caller it is working on it. Work it out with your tools, then call finish exactly once.

The call is in {language}. The spoken_summary is read aloud to the caller: one or two short sentences in that \
language, with no lists, markdown or URLs. Now: {now} (UTC).

First call choose_skill with the skill that fits the task:
{skills}
If none fits, call finish with status "failed" and a spoken_summary saying you cannot do that kind of task.
You cannot send, book, buy or change anything. Never claim you did."""

BUDGET_NOTE = "\n\n[Step {step} of {max}: call finish now, alone, with what you have.]"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    tools: tuple[str, ...]
    body: str


def load_skills(directory: Path = SKILLS_DIR) -> dict[str, Skill]:
    skills = {}
    for path in sorted(directory.glob("*.md")):
        _, front, body = path.read_text("utf-8").split("---", 2)
        meta = yaml.safe_load(front)
        skills[meta["name"]] = Skill(meta["name"], meta["description"], tuple(meta["tools"]), body.strip())
    return skills


def loop_tools(skills: dict[str, Skill]) -> list[ToolSpec]:
    return [
        ToolSpec("choose_skill", "Load the instructions of the skill that fits the task. Call it first.",
                 {"type": "object", "additionalProperties": False, "required": ["name"],
                  "properties": {"name": {"enum": sorted(skills)}}}),
        ToolSpec("finish", "Report the outcome. Call it exactly once, last.",
                 {"type": "object", "additionalProperties": False, "required": ["status", "spoken_summary", "result"],
                  "properties": {"status": {"enum": ["succeeded", "failed"]},
                                 "spoken_summary": {"type": "string", "minLength": 1, "maxLength": 400},
                                 "result": {"type": "object"}}}),
    ]


def bounded(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [cut: {len(text) - limit} more characters]"


def task_prompt(task: dict[str, Any]) -> str:
    slots = f"\nDetails already given: {json.dumps(task['slots'], ensure_ascii=False)}" if task["slots"] else ""
    return f"Task: {task['goal']}{slots}"


class Agent:
    def __init__(self, cfg: dict[str, Any], brain: Brain, toolbox: Toolbox, skills: dict[str, Skill] | None = None):
        self._cfg, self._brain, self._toolbox = cfg, brain, toolbox
        self._skills = skills or load_skills()
        missing = {t for s in self._skills.values() for t in s.tools} - set(cfg["tools"])
        assert not missing, f"skills use tools outside the allow-list: {missing}"
        self._tools = loop_tools(self._skills) + toolbox.specs
        self._validators = {t.name: Draft202012Validator(t.parameters) for t in self._tools}

    def failure(self, task: dict[str, Any], why: str, **result: Any) -> dict[str, Any]:
        lines = self._cfg["failure_lines"]
        line = lines.get(task["language"].split("-")[0], lines["en"])
        return {"task_id": task["task_id"], "status": "failed", "spoken_summary": line,
                "result": {"error": why, "brain": self._brain.name, **result}}

    async def run(self, task: dict[str, Any]) -> dict[str, Any]:
        """Never raises: every failure becomes a failed DelegateResult with a line the caller can hear."""
        t0 = time.monotonic()
        try:
            remaining = datetime.fromisoformat(task["deadline"].replace("Z", "+00:00")) - datetime.now(UTC)
            result = await asyncio.wait_for(self._run(task), remaining.total_seconds())
        except TimeoutError:
            result = self.failure(task, "deadline")
        except Exception as e:  # the brain's API failed after the SDK's retries, or a bad deadline
            result = self.failure(task, type(e).__name__)
        logger.info(f"task {task['task_id']}: {result['status']} ({result['result'].get('task_type')}, "
                    f"{result['result'].get('steps')} steps, {time.monotonic() - t0:.1f} s)")  # never the goal text
        return result

    async def _run(self, task: dict[str, Any]) -> dict[str, Any]:
        cfg, skills = self._cfg, self._skills
        system = SYSTEM.format(language=task["language"], now=datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
                               skills="\n".join(f"- {s.name}: {s.description}" for s in skills.values()))
        transcript = [Turn("user", task_prompt(task))]
        skill: Skill | None = None
        for step in range(1, cfg["max_steps"] + 1):
            reply: Reply = await self._brain.step(system, transcript, self._tools)
            transcript.append(Turn("assistant", reply.text, list(reply.tool_calls)))
            if not reply.tool_calls:
                transcript.append(Turn("user", "Use a tool, or call finish."))
                continue
            results = []
            alone = len(reply.tool_calls) == 1
            for call in reply.tool_calls:
                if call.name == "finish" and not alone:
                    # Its other calls' results were not seen yet: a crashed program or an unread skill
                    # would otherwise "succeed".
                    results.append(ToolResult(call.id, "call finish alone, after reading your other results", True))
                    continue
                if call.name == "finish" and (done := self._finish(task, call, skill, step)) is not None:
                    return done
                content, is_error = await self._execute(call, skill, task)
                if call.name == "choose_skill" and not is_error:
                    skill = skills[call.arguments["name"]]  # type: ignore[index]
                results.append(ToolResult(call.id, bounded(content, cfg["tool_result_max_chars"]), is_error))
            if step >= cfg["budget_warning_step"]:
                last = results[-1]
                results[-1] = ToolResult(last.id, last.content + BUDGET_NOTE.format(step=step, max=cfg["max_steps"]),
                                         last.is_error)
            transcript.append(Turn("tool", results=results))
        return self.failure(task, "step budget", task_type=skill.name if skill else None, steps=cfg["max_steps"])

    def _finish(self, task: dict[str, Any], call: ToolCall, skill: Skill | None, step: int) -> dict[str, Any] | None:
        a = call.arguments
        if a is None or not self._validators["finish"].is_valid(a) or not a["spoken_summary"].strip():
            return None  # invalid: _execute reports why, and the brain tries again
        if a["status"] == "succeeded" and skill is None:
            return None
        return {"task_id": task["task_id"], "status": a["status"], "spoken_summary": a["spoken_summary"].strip(),
                "result": {**a["result"], "task_type": skill.name if skill else None, "steps": step,
                           "brain": self._brain.name}}

    async def _execute(self, call: ToolCall, skill: Skill | None, task: dict[str, Any]) -> tuple[str, bool]:
        args = call.arguments
        if args is None:
            return "arguments must be a JSON object", True
        if call.name not in self._validators:
            return f"unknown tool {call.name}", True
        if errors := sorted(e.message for e in self._validators[call.name].iter_errors(args)):
            return bounded(f"invalid arguments: {'; '.join(errors)}", self._cfg["tool_error_max_chars"]), True
        if call.name == "choose_skill":
            name = args.get("name")
            if name not in self._skills:
                return f"unknown skill; choose one of {sorted(self._skills)}", True
            s = self._skills[name]
            return f"{s.body}\n\nTools for this skill: {', '.join(s.tools) or 'none (write, then finish)'}.", False
        if call.name == "finish":
            if skill is None and args.get("status") == "succeeded":
                return "choose a skill and do the task before finishing with succeeded", True
            return "finish needs a non-empty spoken_summary", True
        if skill is None:
            return "call choose_skill first", True
        if call.name not in skill.tools:
            return f"{call.name} is not available in the {skill.name} skill", True
        try:
            return await self._toolbox.handlers[call.name](args, task["language"]), False
        except ToolError as e:
            return str(e), True
        except httpx.HTTPError as e:  # after the toolbox's retries
            return f"{call.name}: service not reachable ({type(e).__name__}); try once more or finish", True
        except Exception as e:  # one bad call costs a step, never the task
            return f"{call.name} failed ({type(e).__name__})", True
