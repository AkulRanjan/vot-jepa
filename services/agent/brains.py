"""System 2 brains behind one interface (playbook: hosted API first; dots3-note and a Hermes model as benchmark
options). The loop keeps a provider-neutral transcript; each brain converts it to its API's message format.

  Anthropic Messages API: anthropic 2.3.0 (AsyncAnthropic.messages.create, ToolUseBlock, tool_result blocks).
  OpenAI-compatible (vLLM serving dots3-note or Hermes): openai 3.37.0 chat.completions with tools.
"""
import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol, cast


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments object


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None  # None: the brain sent arguments that are not a JSON object


@dataclass(frozen=True)
class ToolResult:
    id: str
    content: str
    is_error: bool = False


@dataclass
class Turn:
    """One transcript entry: role "user" (text), "assistant" (text + tool_calls) or "tool" (results)."""
    role: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)


@dataclass(frozen=True)
class Reply:
    text: str
    tool_calls: list[ToolCall]
    stop: str  # the provider's stop reason, for logs and evals


class Brain(Protocol):
    name: str

    async def step(self, system: str, transcript: list[Turn], tools: list[ToolSpec]) -> Reply: ...


class AnthropicBrain:
    def __init__(self, cfg: dict[str, Any], client: Any = None):
        from anthropic import AsyncAnthropic

        self.name = f"anthropic:{cfg['model']}"
        self._cfg = cfg
        # The key comes from the environment (ANTHROPIC_API_KEY, from .env or the secrets manager), never config.
        self._client: Any = client or AsyncAnthropic(max_retries=cfg["max_retries"], timeout=cfg["timeout_secs"])

    @staticmethod
    def messages(transcript: list[Turn]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in transcript:
            if t.role == "user":
                out.append({"role": "user", "content": t.text})
            elif t.role == "assistant":
                blocks: list[dict[str, Any]] = [{"type": "text", "text": t.text}] if t.text else []
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments or {}}
                           for c in t.tool_calls]
                # An empty reply has no blocks, and the Messages API rejects an empty assistant turn.
                out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no reply)"}]})
            else:
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": r.id, "content": r.content, "is_error": r.is_error}
                    for r in t.results]})
        return out

    async def step(self, system: str, transcript: list[Turn], tools: list[ToolSpec]) -> Reply:
        msg = await self._client.messages.create(
            model=self._cfg["model"], max_tokens=self._cfg["max_tokens"], system=system,
            messages=self.messages(transcript),
            tools=[{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools],
        )
        text = "".join(b.text for b in msg.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, b.input if isinstance(b.input, dict) else None)
                 for b in msg.content if b.type == "tool_use"]
        return Reply(text, calls, msg.stop_reason or "")


class OpenAICompatBrain:
    """A model served by vLLM's OpenAI-compatible API (dots3-note, Hermes): benchmark options for now."""

    def __init__(self, name: str, cfg: dict[str, Any], shared: dict[str, Any], client: Any = None):
        from openai import AsyncOpenAI

        self.name = f"openai_compat:{name}"
        self._model, self._max_tokens = cfg["model"], shared["max_tokens"]
        self._client: Any = client or AsyncOpenAI(base_url=cfg["base_url"],
                                                  api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
                                                  timeout=shared["timeout_secs"])

    @staticmethod
    def messages(system: str, transcript: list[Turn]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for t in transcript:
            if t.role == "user":
                out.append({"role": "user", "content": t.text})
            elif t.role == "assistant":
                m: dict[str, Any] = {"role": "assistant", "content": t.text or None}
                if t.tool_calls:
                    m["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                        "name": c.name, "arguments": json.dumps(c.arguments or {})}} for c in t.tool_calls]
                out.append(m)
            else:
                out += [{"role": "tool", "tool_call_id": r.id, "content": r.content} for r in t.results]
        return out

    async def step(self, system: str, transcript: list[Turn], tools: list[ToolSpec]) -> Reply:
        r = await self._client.chat.completions.create(
            model=self._model, max_tokens=self._max_tokens, messages=self.messages(system, transcript),
            tools=[{"type": "function", "function": {"name": t.name, "description": t.description,
                                                     "parameters": t.parameters}} for t in tools],
        )
        choice = r.choices[0]
        calls = []
        for c in choice.message.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            calls.append(ToolCall(c.id, c.function.name, args if isinstance(args, dict) else None))
        return Reply(choice.message.content or "", calls, choice.finish_reason or "")


def build_brain(cfg: dict[str, Any], name: str | None = None) -> Brain:
    """`name` (default: the configured provider) is "anthropic" or an `openai_compat` entry, e.g. "dots3-note"."""
    name = name or cfg["provider"]
    if name == "anthropic":
        return AnthropicBrain(cfg["anthropic"])
    shared = cfg["openai_compat"]
    return OpenAICompatBrain(name, cast(dict[str, Any], shared[name]), shared)
