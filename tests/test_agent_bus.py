"""The delegate bus and worker on fakeredis (unit tests; tests/integration/test_system2.py uses real Valkey)."""
import asyncio
import json

import fakeredis

from services.agent.bus import CONFIG, DelegateBus
from services.agent.worker import Worker
from tests.test_agent_loop import task


def bus(**cfg) -> DelegateBus:
    return DelegateBus(fakeredis.FakeAsyncRedis(decode_responses=True), {**CONFIG, **cfg})


def result(task_id="d-1", status="succeeded"):
    return {"task_id": task_id, "status": status, "spoken_summary": "It is 30.", "result": {}}


async def callbacks(b: DelegateBus) -> list[dict]:
    return [json.loads(f["result"]) for _, f in await b._r.xrange(CONFIG["callbacks_stream"])]


def test_tasks_are_taken_once_and_deleted_when_done():
    async def go():
        b = bus()
        await b.ensure_group()
        await b.ensure_group()  # idempotent
        await b.submit(task())
        [(mid, got)] = await b.take("w1", 5, 10)
        assert got == task() and await b.take("w2", 5, 10) == []
        await b.done(mid)
        return await b._r.xlen(CONFIG["tasks_stream"])

    assert asyncio.run(go()) == 0  # no user text left in the stream


def test_a_task_left_by_a_dead_worker_is_reclaimed():
    async def go():
        b = bus(reclaim_idle_secs=0)
        await b.ensure_group()
        await b.submit(task())
        await b.take("dead-worker", 1, 10)
        return await b.take("w2", 1, 10)

    assert [t["task_id"] for _, t in asyncio.run(go())] == ["d-1"]


def test_result_is_left_for_a_live_call_and_delivered_once():
    async def go():
        b = bus()
        await b.set_live("s-1")
        assert await b.publish(task(), result()) == "spoken"
        assert await b.publish(task(), result()) == "duplicate"
        [(_, got)] = await b.results("s-1", "0", None)
        assert got == result()
        return [await b.claim("d-1"), await b.claim("d-1")], await callbacks(b)

    assert asyncio.run(go()) == ([True, False], [])


def test_result_for_an_ended_call_goes_to_the_callback():
    async def go():
        b = bus()
        assert await b.publish(task(), result()) == "callback"
        return await callbacks(b), await b.claim("d-1")

    assert asyncio.run(go()) == ([result()], False)


def test_hang_up_race_delivers_exactly_once():
    """The agent sees the call live, the gateway hangs up and drains, the agent re-checks: one callback."""
    async def go():
        b = bus()
        await b.set_live("s-1")
        assert await b.publish(task(), result()) == "spoken"
        await b.clear_live("s-1")  # gateway: not live first, then drain
        for _, r in await b.results("s-1", "0", None):
            await b.callback("s-1", r, "push")
        await b.callback("s-1", result(), "push")  # the agent's late check
        return await callbacks(b)

    assert asyncio.run(go()) == [result()]


class FixedAgent:
    def __init__(self, out):
        self.out, self.ran = out, []

    async def run(self, t):
        self.ran.append(t["task_id"])
        return self.out

    def failure(self, t, why, **kw):
        return {"task_id": t["task_id"], "status": "failed", "spoken_summary": "Sorry.", "result": {"error": why}}


def test_worker_runs_publishes_and_acks():
    async def go():
        b = bus()
        await b.ensure_group()
        await b.submit(task())
        await b.submit({"task_id": "bad"})  # invalid: dropped, never retried
        w = Worker(b, FixedAgent(result()))  # type: ignore[arg-type]
        for mid, t in await b.take("w", 5, 10):
            await w._slots.acquire()
            await w.handle(mid, t)
        return await callbacks(b), await b._r.xlen(CONFIG["tasks_stream"]), w

    sent, left, w = asyncio.run(go())
    assert sent == [result()] and left == 0 and w._agent.ran == ["d-1"]


def test_worker_replaces_an_invalid_result_with_a_failure():
    async def go():
        b = bus()
        await b.ensure_group()
        await b.submit(task())
        w = Worker(b, FixedAgent({"task_id": "d-1", "status": "maybe"}))  # type: ignore[arg-type]
        [(mid, t)] = await b.take("w", 1, 10)
        await w._slots.acquire()
        await w.handle(mid, t)
        return await callbacks(b)

    assert [r["status"] for r in asyncio.run(go())] == ["failed"]


def test_result_left_for_a_call_that_then_ends_is_called_back():
    async def go():
        b = bus(live_ttl_secs=0.05, results_ttl_secs=1)
        await b.set_live("s-1")
        w = Worker(b, FixedAgent(result()), cfg={"workers": 1, "bus": {**CONFIG, "live_ttl_secs": 0.05,
                                                                       "results_ttl_secs": 1}})  # type: ignore[arg-type]
        assert await b.publish(task(), result()) == "spoken"
        await b.clear_live("s-1")  # the gateway died without draining
        await w._ensure_delivered(task(), result())
        return await callbacks(b)

    assert asyncio.run(go()) == [result()]
