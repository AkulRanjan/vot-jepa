"""System 2 against real services: Docker for the sandbox, Wikipedia's API, Valkey, and the real brain.
Run with `make test-integration`. Nothing is mocked; a missing service, Docker daemon or brain server fails these
tests, it never skips them. The brain tests need the brain's vLLM server (default: the Talker's; see
services/agent/config.yaml).
Valkey: services/agent/config.yaml, or VA_BUS_URL (use it when another Redis already holds port 6379).
"""
import asyncio
import json
import os
import subprocess
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from evals.system2_eval import TASKS, run
from services.agent.brains import build_brain
from services.agent.bus import CONFIG as BUS
from services.agent.bus import DelegateBus
from services.agent.loop import Agent
from services.agent.sandbox import DockerSandbox
from services.agent.tools import Toolbox
from services.agent.worker import CFG, RESULT, Worker

pytestmark = pytest.mark.integration


PREFIX = f"va-sandbox-it-{uuid.uuid4().hex[:6]}-"  # this run's containers only, never a live agent's


def sandbox(**cfg) -> DockerSandbox:
    return DockerSandbox({**CFG["sandbox"], "name_prefix": PREFIX, **cfg})


def leftover_containers() -> str:
    return subprocess.run(["docker", "ps", "-q", "--filter", f"name={PREFIX}"], capture_output=True,
                          text=True).stdout.strip()


def test_sandbox_runs_python():
    r = asyncio.run(sandbox().run("print(sum(range(10)))"))
    assert (r.exit_code, r.stdout.strip(), r.timed_out) == (0, "45", False)


@pytest.mark.parametrize("code", [
    "import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)",  # no network
    "open('/etc/escape', 'w').write('x')",                                    # read-only root filesystem
    "import os; os.setuid(0)",                                                # unprivileged, no capabilities
])
def test_sandbox_blocks_network_writes_and_privileges(code):
    r = asyncio.run(sandbox().run(code))
    assert r.exit_code != 0 and not r.timed_out, r


def test_sandbox_allows_scratch_files_in_tmp():
    r = asyncio.run(sandbox().run("open('/tmp/x', 'w').write('ok'); print(open('/tmp/x').read())"))
    assert r.stdout.strip() == "ok"


def test_sandbox_kills_a_runaway_program():
    r = asyncio.run(sandbox(timeout_secs=3).run("while True: pass"))
    assert r.timed_out
    assert leftover_containers() == "", "a sandbox container outlived its timeout"


def test_wikipedia_tools():
    async def go():
        tb = Toolbox(CFG)
        try:
            hits = json.loads(await tb.web_search({"query": "capital of Australia"}, "en-US"))
            page = json.loads(await tb.read_page({"title": "Canberra"}, "en-US"))
            es = json.loads(await tb.web_search({"query": "Luna"}, "es-US"))
        finally:
            await tb.aclose()
        return hits, page, es

    hits, page, es = asyncio.run(go())
    assert any("Canberra" in h["title"] for h in hits)
    assert "Australia" in page["text"] and page["url"] == "https://en.wikipedia.org/wiki/Canberra"
    assert es


def private_cfg() -> dict:
    """Stream and key names of its own, so a test never takes, holds or acks a real caller's task."""
    tag = f"it-{uuid.uuid4().hex[:8]}"
    return {**BUS, **{k: f"{BUS[k]}{tag}:" if k.endswith("_prefix") else f"{BUS[k]}:{tag}"
                      for k in ("tasks_stream", "callbacks_stream", "awaiting_key", "results_prefix", "live_prefix",
                                "delivered_prefix", "spoken_prefix", "called_back_prefix")}}


async def drop(b: DelegateBus, cfg: dict) -> None:
    await b._r.delete(cfg["tasks_stream"], cfg["callbacks_stream"], cfg["awaiting_key"], cfg["awaiting_key"] + ":data")


def test_bus_round_trip_over_valkey():
    async def go():
        cfg = private_cfg()
        b = DelegateBus.connect(os.environ.get("VA_BUS_URL"), cfg)
        session = f"s-it-{uuid.uuid4().hex[:8]}"
        task = {"task_id": f"d-{uuid.uuid4().hex}", "session_id": session, "turn_id": "t-1", "goal": "x",
                "slots": {}, "language": "en-US", "deadline": "2099-01-01T00:00:00Z", "callback_channel": "push"}
        try:
            await b.ensure_group()
            await b.set_live(session)
            await b.submit(task)
            [(mid, taken)] = await b.take("it", 10, 500)
            result = {"task_id": task["task_id"], "status": "succeeded", "spoken_summary": "Done.", "result": {}}
            outcome = await b.publish(task, result)
            got = await b.results(session, "0", None)
            await b.done(mid)
            claimed = await b.claim(task["task_id"], "gateway:it")
            await b.clear_live(session)
        finally:
            await drop(b, cfg)
            await b.aclose()
        return taken == task, outcome, [r for _, r in got], claimed, result

    same, outcome, got, claimed, result = asyncio.run(go())
    assert same and outcome == "spoken" and got == [result] and claimed


def test_worker_survives_an_idle_queue():
    """Regression: with redis-py's default 5 s socket timeout, an idle blocking read killed the worker."""
    class NoAgent:
        async def run(self, task):
            raise AssertionError("no task expected")

    async def go():
        cfg = private_cfg()
        b = DelegateBus.connect(os.environ.get("VA_BUS_URL"), cfg)
        worker = Worker(b, NoAgent(), cfg={**CFG, "bus": cfg})  # type: ignore[arg-type]
        try:
            await b.ensure_group()
            await asyncio.wait_for(worker.run_forever(), 12)
        except TimeoutError:
            return "alive"
        finally:
            await drop(b, cfg)
            await b.aclose()
        return "returned"

    assert asyncio.run(go()) == "alive"


def test_a_cancelled_run_leaves_no_container():
    """The task deadline cancels run_python mid-run: the container must go with it."""
    async def go():
        try:
            await asyncio.wait_for(sandbox().run("while True: pass"), 3)
        except TimeoutError:
            pass
    asyncio.run(go())
    assert leftover_containers() == "", "a sandbox container outlived its cancelled run"


def test_every_task_type_completes_with_the_real_brain():
    """The Phase 2 gate: delegated tasks complete for the first three task types."""
    items = [json.loads(line) for line in TASKS.read_text("utf-8").splitlines() if line.strip()]
    report = asyncio.run(run(items))
    print(json.dumps(report["by_type"], indent=2))
    assert report["every_type_completed_at_least_once"], report["tasks"]


def test_a_delegated_task_goes_through_the_bus_and_comes_back():
    """Gateway side of the bus -> worker with the real brain -> result for the live call."""
    async def go():
        cfg = private_cfg()
        b = DelegateBus.connect(os.environ.get("VA_BUS_URL"), cfg)
        toolbox = Toolbox(CFG)
        worker = Worker(b, Agent(CFG, build_brain(CFG["brain"]), toolbox), cfg={**CFG, "bus": cfg})
        session = f"s-it-{uuid.uuid4().hex[:8]}"
        deadline = (datetime.now(UTC) + timedelta(seconds=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
        task = {"task_id": f"d-{uuid.uuid4().hex}", "session_id": session, "turn_id": "t-1",
                "goal": "What is 15 percent of 240?", "slots": {}, "language": "en-US", "deadline": deadline,
                "callback_channel": "push"}
        await b.ensure_group()
        running = asyncio.create_task(worker.run_forever())
        try:
            await b.set_live(session)
            await b.submit(task)
            for _ in range(180):
                await b.set_live(session)
                if got := await b.results(session, "0", 500):
                    return got[0][1]
            raise AssertionError("no result within 90 s")
        finally:
            running.cancel()
            await b.clear_live(session)
            await drop(b, cfg)
            await toolbox.aclose()
            await b.aclose()

    result = asyncio.run(go())
    assert RESULT.is_valid(result) and result["status"] == "succeeded", result
    assert "36" in result["spoken_summary"] + json.dumps(result["result"])
