"""System 2 worker: takes delegate tasks off the bus, runs them, publishes results. The call never waits on it.

    python -m services.agent.worker            # needs Valkey, Docker (for run_python) and ANTHROPIC_API_KEY
"""
import asyncio
import json
import os
import socket
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from loguru import logger

from services.agent.brains import build_brain
from services.agent.bus import DelegateBus
from services.agent.loop import Agent
from services.agent.tools import Toolbox

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["agent"]
_SCHEMA = json.loads((ROOT / "contracts/delegate.schema.json").read_text("utf-8"))
TASK = Draft202012Validator({"$defs": _SCHEMA["$defs"], "$ref": "#/$defs/DelegateTask"})
RESULT = Draft202012Validator({"$defs": _SCHEMA["$defs"], "$ref": "#/$defs/DelegateResult"})


class Worker:
    def __init__(self, bus: DelegateBus, agent: Agent, cfg: dict[str, Any] = CFG, consumer: str | None = None):
        self._bus, self._agent, self._cfg = bus, agent, cfg
        self._consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self._slots = asyncio.Semaphore(cfg["workers"])
        self._tasks: set[asyncio.Task] = set()

    async def handle(self, message_id: str, task: dict[str, Any]) -> None:
        try:
            await self._handle(task)
            await self._bus.done(message_id)
        except Exception as e:  # left pending: another worker reclaims it, and publish() is idempotent
            logger.error(f"task {task.get('task_id')}: {type(e).__name__}; it stays queued and is retried")
        finally:
            self._slots.release()

    async def _handle(self, task: dict[str, Any]) -> None:
        if errors := sorted(e.message for e in TASK.iter_errors(task)):
            logger.error(f"dropping an invalid delegate task {task.get('task_id')}: {len(errors)} errors")
            return  # acked and dropped: it would fail the same way every time
        result = await self._agent.run(task)
        if not RESULT.is_valid(result):  # never retried for this: it would fail the same way
            result = self._agent.failure(task, "invalid result")
        outcome = await self._bus.publish(task, result)
        logger.info(f"task {task['task_id']}: result {outcome}")
        if outcome == "spoken":
            self._spawn(self._ensure_delivered(task, result))

    async def _ensure_delivered(self, task: dict[str, Any], result: dict[str, Any]) -> None:
        """A result left for a live call that ends (or whose gateway dies) before speaking it goes to the callback."""
        every = self._cfg["bus"]["live_ttl_secs"]
        for _ in range(int(self._cfg["bus"]["results_ttl_secs"] // every)):
            await asyncio.sleep(every)
            if await self._bus.delivered(task["task_id"]):
                return
            if not await self._bus.is_live(task["session_id"]):
                await self._bus.callback(task["session_id"], result, task["callback_channel"])
                return

    def _spawn(self, coro) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def run_forever(self, block_ms: int = 5000) -> None:
        await self._bus.ensure_group()
        while True:
            await self._slots.acquire()  # a free worker first; handle() gives it back
            got = await self._bus.take(self._consumer, 1, block_ms)
            if not got:
                self._slots.release()
                continue
            self._spawn(self.handle(*got[0]))


async def main() -> None:
    bus = DelegateBus.connect(os.environ.get("VA_BUS_URL"))
    toolbox = Toolbox(CFG)
    try:
        await Worker(bus, Agent(CFG, build_brain(CFG["brain"]), toolbox)).run_forever()
    finally:
        await toolbox.aclose()
        await bus.aclose()


if __name__ == "__main__":
    asyncio.run(main())
