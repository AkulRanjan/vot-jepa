"""The Talker: the speech-LLM on vLLM's OpenAI-compatible endpoint. The gateway sends it each turn's audio as an
`input_audio` part (supported by vLLM 0.31.0, docs: features/multimodal_inputs) plus history and tool schemas."""
import os
from pathlib import Path
from typing import Any

import yaml
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.openai.llm import OpenAILLMService

from services.decision.settings import tool_contracts

CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["talker"]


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


def build_talker() -> OpenAILLMService:
    return OpenAILLMService(
        api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
        base_url=CONFIG["base_url"],
        settings=OpenAILLMService.Settings(
            model=CONFIG["model"], temperature=CONFIG["temperature"], system_instruction=CONFIG["system_prompt"]
        ),
    )
