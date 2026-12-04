"""System 2 worker: takes delegate tasks off the bus, runs them, publishes results. The call never waits on it.

    python -m services.agent.worker            # needs Valkey, Docker (for run_python) and the brain's vLLM server
"""
import asyncio
import json
import os
import socket
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from loguru import logger

from services.agent.brains import build_brain
from services.agent.bus import DelegateBus
from services.agent.loop import Agent
from services.agent.sandbox import DockerSandbox
from services.agent.tools import Toolbox

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["agent"]
_SCHEMA = json.loads((ROOT / "contracts/delegate.schema.json").read_text("utf-8"))
TASK = Draft202012Validator({"$defs": _SCHEMA["$defs"], "$ref": "#/$defs/DelegateTask"})
RESULT = Draft202012Validator({"$defs": _SCHEMA["$defs"], "$ref": "#/$defs/DelegateResult"})


def task_problem(task: dict[str, Any] | None) -> str | None:
    """Why a queued entry cannot be run (it is acked and dropped: it would fail the same way every time)."""
    if task is None:
        return "not a task"
    if errors := list(TASK.iter_errors(task)):
        return f"{len(errors)} schema errors"
    try:
        datetime.fromisoformat(task["deadline"].replace("Z", "+00:00"))
    except ValueError:
        return "deadline is not a date"
    return None


class Worker:
    def __init__(self, bus: DelegateBus, agent: Agent, cfg: dict[str, Any] = CFG, consumer: str | None = None):
        self._bus, self._agent, self._cfg = bus, agent, cfg
        self._consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self._slots = asyncio.Semaphore(cfg["workers"])
        self._tasks: set[asyncio.Task] = set()

    async def handle(self, message_id: str, task: dict[str, Any] | None) -> None:
        try:
            if problem := task_problem(task):
                logger.error(f"dropping queued entry {message_id}: {problem}")
            else:
                await self._handle(task)  # type: ignore[arg-type]
            await self._bus.done(message_id)
        except Exception as e:  # left pending: a worker reclaims it, and publishing again is harmless
            logger.error(f"entry {message_id}: {type(e).__name__}; it stays queued and is retried")
        finally:
            self._slots.release()

    async def _handle(self, task: dict[str, Any]) -> None:
        result = await self._agent.run(task)
        if not RESULT.is_valid(result):  # never retried for this: it would fail the same way
            result = self._agent.failure(task, "invalid result")
        outcome = await self._publish(task, result)
        logger.info(f"task {task['task_id']}: result {outcome}")

    async def _publish(self, task: dict[str, Any], result: dict[str, Any]) -> str:
        """Retries a publish while holding the result: a Valkey blip must not turn a finished task into a
        reclaimed, past-deadline failure. Gives up (the task stays queued) after publish_retry_secs."""
        backoff, limit = self._cfg["bus"]["retry_backoff_secs"], self._cfg["bus"]["publish_retry_secs"]
        loop = asyncio.get_running_loop()
        give_up, failures = loop.time() + limit, 0
        while True:
            try:
                return await self._bus.publish(task, result)
            except Exception as e:
                if loop.time() >= give_up:
                    raise
                wait = backoff[min(failures, len(backoff) - 1)]
                failures += 1
                logger.warning(f"task {task['task_id']}: publish failed ({type(e).__name__}); retrying in {wait} s")
                await asyncio.sleep(wait)

    def _spawn(self, coro) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _sweep_forever(self) -> None:
        while True:
            await asyncio.sleep(self._cfg["bus"]["sweep_secs"])
            try:
                if sent := await self._bus.sweep():
                    logger.info(f"{sent} undelivered result(s) sent to the callback")
            except Exception as e:
                logger.warning(f"sweep: {type(e).__name__}")

    async def run_forever(self) -> None:
        """Never returns on a bus error: it backs off and tries again (Valkey restarts, idle timeouts)."""
        backoff = self._cfg["bus"]["retry_backoff_secs"]
        failures = 0
        self._spawn(self._sweep_forever())
        try:
            await self._take_forever(backoff, failures)
        finally:  # shutdown: stop the sweep and running tasks before the bus and toolbox close under them
            for t in list(self._tasks):
                t.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _take_forever(self, backoff: list[float], failures: int) -> None:
        while True:
            await self._slots.acquire()  # a free worker first; handle() gives it back
            try:
                if failures:
                    await self._bus.ensure_group()  # Valkey may have restarted empty
                got = await self._bus.take(self._consumer, 1, self._cfg["bus"]["block_ms"])
                failures = 0
            except Exception as e:
                self._slots.release()
                wait = backoff[min(failures, len(backoff) - 1)]
                failures += 1
                logger.warning(f"bus unavailable ({type(e).__name__}); retrying in {wait} s")
                await asyncio.sleep(wait)
                continue
            if not got:
                self._slots.release()
                continue
            self._spawn(self.handle(*got[0]))


async def main() -> None:
    bus = DelegateBus.connect(os.environ.get("VA_BUS_URL"))
    sandbox = DockerSandbox(CFG["sandbox"])
    await sandbox.ensure_image()  # fail at start (compose restarts it) rather than on every compute task
    toolbox = Toolbox(CFG, sandbox=sandbox)
    try:
        await bus.ensure_group()
        await Worker(bus, Agent(CFG, build_brain(CFG["brain"]), toolbox)).run_forever()
    finally:
        await toolbox.aclose()
        await bus.aclose()


if __name__ == "__main__":
    asyncio.run(main())
