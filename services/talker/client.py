"""The Talker: the speech-LLM on vLLM's OpenAI-compatible endpoint. The gateway sends it each turn's audio as an
`input_audio` part (supported by vLLM 0.31.0, docs: features/multimodal_inputs) plus history and tool schemas."""
import asyncio
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import yaml
from openai import APIConnectionError, APIStatusError
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService

from services.decision.settings import tool_contracts

CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["talker"]

# Called with failed=False before the retry and failed=True when the retry also fails; returns the line to speak.
OnStall = Callable[[bool], Awaitable[str | None]]


def tool_schemas(names: list[str]) -> list[FunctionSchema]:
    """Tool contracts as the Talker sees them: our x- annotations stripped, JSON Schema kept."""
    contracts = tool_contracts()
    missing = set(names) - contracts.keys()
    assert not missing, f"allow-listed tools with no contract: {missing}"

    def plain(prop: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in prop.items() if not k.startswith("x-")}

    return [FunctionSchema(name=n, description=contracts[n]["description"],
                           properties={k: plain(p) for k, p in contracts[n]["properties"].items()},
                           required=contracts[n]["required"]) for n in names]


class _Started:
    """A completion stream whose first chunk has already been read."""

    def __init__(self, first: Any, stream: Any):
        self._first, self._stream = first, stream

    async def __aiter__(self) -> AsyncIterator[Any]:
        yield self._first
        async for chunk in self._stream:
            yield chunk

    async def close(self) -> None:
        await self._stream.close()


def _transient(e: Exception) -> bool:
    return isinstance(e, TimeoutError | APIConnectionError) or (
        isinstance(e, APIStatusError) and (e.status_code >= 500 or e.status_code == 429))


class Talker(OpenAILLMService):
    """Playbook failure behaviour for the Talker: no first chunk within `stall_secs` (or an API error) means the
    gateway's "one moment" line is spoken and the request is retried once."""

    def __init__(self, *, stall_secs: float, on_stall: OnStall, **kwargs):
        super().__init__(**kwargs)
        self._stall_secs, self._on_stall = stall_secs, on_stall

    async def _first_chunk(self, context: LLMContext) -> Any:
        stream = await asyncio.wait_for(super().get_chat_completions(context), self._stall_secs)
        try:
            # vLLM sends its first chunk once the first token exists, so this bounds time to first token.
            return _Started(await asyncio.wait_for(stream.__anext__(), self._stall_secs), stream)
        except StopAsyncIteration:
            return stream  # an empty completion: nothing to prepend
        except BaseException:
            await stream.close()
            raise

    async def get_chat_completions(self, context: LLMContext) -> Any:
        for failed in (False, True):
            try:
                return await self._first_chunk(context)
            except Exception as e:
                if not _transient(e):
                    raise  # a 4xx is our request's fault; pipecat's handler repairs the context
                if text := await self._on_stall(failed):
                    await self.push_frame(TTSSpeakFrame(text))
                if failed:
                    raise
        raise AssertionError("unreachable")


def build_talker(language: str, on_stall: OnStall) -> Talker:
    return Talker(
        stall_secs=CONFIG["stall_secs"],
        on_stall=on_stall,
        api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
        base_url=CONFIG["base_url"],
        settings=OpenAILLMService.Settings(
            model=CONFIG["model"], temperature=CONFIG["temperature"],
            system_instruction=CONFIG["system_prompt"].format(language=language),
        ),
    )
