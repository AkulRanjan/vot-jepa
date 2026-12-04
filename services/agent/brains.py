"""System 2 brains behind one interface. Every brain is self-hosted, with no external keys (docs/decisions/0005):
Voxtral on the Talker's vLLM server by default; dots3-note and Hermes are optional entries for bigger hardware.
The loop keeps a provider-neutral transcript; the brain converts it to its API's message format.

  OpenAI-compatible (vLLM): openai 3.37.0 chat.completions with tools.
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


class OpenAICompatBrain:
    """A model served by vLLM's OpenAI-compatible API: Voxtral (default), dots3-note or Hermes."""

    def __init__(self, name: str, cfg: dict[str, Any], shared: dict[str, Any], client: Any = None):
        from openai import AsyncOpenAI

        self.name = f"openai_compat:{name}"
        self._model, self._max_tokens, self._temperature = cfg["model"], shared["max_tokens"], shared["temperature"]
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
                # Calls or text, never both or neither: Mistral's validator may refuse either (not confirmed: it
                # is not installed here). Text said beside calls is dropped from the history.
                m: dict[str, Any] = {"role": "assistant",
                                     "content": None if t.tool_calls else (t.text or "(no reply)")}
                if t.tool_calls:
                    m["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                        "name": c.name, "arguments": json.dumps(c.arguments or {})}} for c in t.tool_calls]
                out.append(m)
            else:
                out += [{"role": "tool", "tool_call_id": r.id, "content": r.content} for r in t.results]
        return out

    async def step(self, system: str, transcript: list[Turn], tools: list[ToolSpec]) -> Reply:
        r = await self._client.chat.completions.create(
            model=self._model, max_tokens=self._max_tokens, temperature=self._temperature,
            messages=self.messages(system, transcript),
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
    """`name` (default: the configured provider) is an `openai_compat` entry, e.g. "voxtral-mini-3b"."""
    name = name or cfg["provider"]
    shared = cfg["openai_compat"]
    return OpenAICompatBrain(name, cast(dict[str, Any], shared[name]), shared)
