"""The delegate bus and worker on fakeredis (unit tests; tests/integration/test_system2.py uses real Valkey)."""
import asyncio
import json
import random

import fakeredis

from services.agent.bus import CALLBACK_OWNER, CONFIG, DelegateBus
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

    assert [t["task_id"] for _, t in asyncio.run(go()) if t] == ["d-1"]


def test_a_malformed_entry_comes_back_as_none():
    async def go():
        b = bus()
        await b.ensure_group()
        await b._r.xadd(CONFIG["tasks_stream"], {"task": "not json"})
        await b._r.xadd(CONFIG["tasks_stream"], {"other": "field"})
        return [t for _, t in await b.take("w", 5, 10)]

    assert asyncio.run(go()) == [None, None]


def test_result_for_a_live_call_is_left_for_it_and_claimed_once():
    async def go():
        b = bus()
        await b.set_live("s-1")
        assert await b.publish(task(), result()) == "spoken"
        assert await b.publish(task(), result()) == "spoken"  # a re-run publishes again: harmless
        got = [r for _, r in await b.results("s-1", "0", None)]
        claims = [await b.claim("d-1", "gateway:s-1"), await b.claim("d-1", CALLBACK_OWNER)]
        return got, claims, await callbacks(b), await b._r.zcard(CONFIG["awaiting_key"])

    got, claims, sent, awaiting = asyncio.run(go())
    assert got == [result(), result()] and claims == [True, False] and sent == [] and awaiting == 1


def test_result_for_an_ended_call_is_called_back_once_however_often_it_is_published():
    async def go():
        b = bus()
        assert await b.publish(task(), result()) == "callback"
        assert await b.publish(task(), result()) == "callback"
        return await callbacks(b), await b.owner("d-1")

    assert asyncio.run(go()) == ([result()], CALLBACK_OWNER)


def test_sweep_calls_back_what_an_ended_call_never_spoke():
    async def go():
        b = bus(live_ttl_secs=0.05, sweep_after_secs=0)
        for t in ("unspoken", "spoken", "held"):
            await b.set_live(f"s-{t}")
            await b.publish(task(task_id=f"d-{t}", session_id=f"s-{t}"), result(f"d-{t}"))
        await b.mark_spoken("d-spoken")
        await b.claim("d-held", "gateway:s-held")  # the gateway claimed it, then died before saying it
        await asyncio.sleep(0.1)  # every live key lapses: the calls are over
        sent = await b.sweep()
        return sent, [r["task_id"] for r in await callbacks(b)], await b._r.zcard(CONFIG["awaiting_key"])

    sent, called_back, left = asyncio.run(go())
    assert sent == 2 and sorted(called_back) == ["d-held", "d-unspoken"] and left == 0


def test_sweep_leaves_results_for_calls_still_live():
    async def go():
        b = bus(live_ttl_secs=0.05, sweep_after_secs=0)
        await b.set_live("s-1")
        await b.publish(task(), result())
        await asyncio.sleep(0.1)
        await b.set_live("s-1")  # the gateway refreshed it
        return await b.sweep(), await b._r.zcard(CONFIG["awaiting_key"])

    assert asyncio.run(go()) == (0, 1)


def test_hang_up_race_delivers_exactly_once_under_any_interleaving():
    """The agent publishes, the gateway hangs up and drains, and a worker sweeps, in random order and timing: one
    callback per result, never zero, never two."""
    async def one(seed: int) -> list[dict]:
        rng = random.Random(seed)
        b = bus(live_ttl_secs=0.01, sweep_after_secs=0)
        await b.set_live("s-1")

        async def agent():
            await asyncio.sleep(rng.random() * 0.01)
            await b.publish(task(), result())

        async def gateway():
            await asyncio.sleep(rng.random() * 0.01)
            await b.clear_live("s-1")
            for _, r in await b.results("s-1", "0", None):
                await b.callback("s-1", r, "push", owner="gateway:s-1")

        async def sweeper():
            await asyncio.sleep(rng.random() * 0.02)
            await b.sweep()

        await asyncio.gather(agent(), gateway(), sweeper())
        await asyncio.sleep(0.02)
        await b.sweep()  # a later sweep catches anything the race left
        return await callbacks(b)

    for seed in range(40):
        assert asyncio.run(one(seed)) == [result()], seed


class FixedAgent:
    def __init__(self, out):
        self.out, self.ran = out, []

    async def run(self, t):
        self.ran.append(t["task_id"])
        return self.out

    def failure(self, t, why, **kw):
        return {"task_id": t["task_id"], "status": "failed", "spoken_summary": "Sorry.", "result": {"error": why}}


async def handle_all(w: Worker, b: DelegateBus) -> None:
    for mid, t in await b.take("w", 10, 10):
        await w._slots.acquire()
        await w.handle(mid, t)


def test_worker_runs_publishes_acks_and_drops_entries_it_cannot_run():
    async def go():
        b = bus()
        await b.ensure_group()
        await b.submit(task())
        await b.submit({"task_id": "bad"})  # invalid: dropped, never retried
        await b.submit(task(task_id="d-2", deadline="2026-02-30T00:00:00Z"))  # matches the pattern, not a date
        await b._r.xadd(CONFIG["tasks_stream"], {"task": "garbage"})
        w = Worker(b, FixedAgent(result()))  # type: ignore[arg-type]
        await handle_all(w, b)
        return await callbacks(b), await b._r.xlen(CONFIG["tasks_stream"]), w

    sent, left, w = asyncio.run(go())
    assert sent == [result()] and left == 0 and w._agent.ran == ["d-1"]


def test_worker_replaces_an_invalid_result_with_a_failure():
    async def go():
        b = bus()
        await b.ensure_group()
        await b.submit(task())
        await handle_all(Worker(b, FixedAgent({"task_id": "d-1", "status": "maybe"})), b)  # type: ignore[arg-type]
        return await callbacks(b)

    assert [r["status"] for r in asyncio.run(go())] == ["failed"]


def test_worker_survives_bus_errors():
    class Flaky:
        def __init__(self):
            self.calls = 0

        async def take(self, consumer, count, block_ms):
            self.calls += 1
            if self.calls <= 2:
                raise ConnectionError("valkey restarting")
            await asyncio.sleep(0.01)
            return []

        async def ensure_group(self):
            pass

        async def sweep(self):
            return 0

    async def go():
        flaky = Flaky()
        cfg = {"workers": 1, "bus": {**CONFIG, "retry_backoff_secs": [0.01], "block_ms": 10, "sweep_secs": 60}}
        w = Worker(flaky, FixedAgent(result()), cfg=cfg)  # type: ignore[arg-type]
        try:
            await asyncio.wait_for(w.run_forever(), 0.3)
        except TimeoutError:
            pass
        return flaky.calls

    assert asyncio.run(go()) > 3  # kept reading after two failures


def test_spoken_and_called_back_never_both_under_any_interleaving():
    """The gateway may be saying a result while it hangs up, the agent publishes, and a worker sweeps: each result
    is either spoken or called back, exactly once."""
    async def one(seed: int) -> tuple[bool, int]:
        rng = random.Random(seed)
        b = bus(sweep_after_secs=0)  # the gateway keeps the call live until it hangs up, as it refreshes it
        await b.set_live("s-1")
        await b.publish(task(), result())
        gateway_speaks = rng.random() < 0.5

        async def gateway():
            await asyncio.sleep(rng.random() * 0.01)
            if gateway_speaks and await b.claim("d-1", "gateway:s-1"):
                await asyncio.sleep(rng.random() * 0.01)
                await b.mark_spoken("d-1")  # the bot finished saying it
            await b.clear_live("s-1")
            for _, r in await b.results("s-1", "0", None):
                if not await b.spoken(r["task_id"]):
                    await b.callback("s-1", r, "push", owner="gateway:s-1")

        async def sweeper():
            await asyncio.sleep(rng.random() * 0.03)
            await b.sweep()

        await asyncio.gather(gateway(), sweeper())
        await asyncio.sleep(0.02)
        await b.sweep()
        return await b.spoken("d-1"), len(await callbacks(b))

    for seed in range(40):
        was_spoken, called_back = asyncio.run(one(seed))
        assert (was_spoken, called_back) in ((True, 0), (False, 1)), seed


def test_worker_retries_a_publish_while_holding_the_result():
    class FlakyPublish:
        def __init__(self, real):
            self.real, self.fails = real, 2

        def __getattr__(self, name):
            return getattr(self.real, name)

        async def publish(self, t, r):
            if self.fails:
                self.fails -= 1
                raise ConnectionError("valkey blip")
            return await self.real.publish(t, r)

    async def go():
        b = bus()
        await b.ensure_group()
        await b.submit(task())
        cfg = {"workers": 1, "bus": {**CONFIG, "retry_backoff_secs": [0.01], "publish_retry_secs": 5}}
        agent = FixedAgent(result())
        w = Worker(FlakyPublish(b), agent, cfg=cfg)  # type: ignore[arg-type]
        await handle_all(w, b)
        return await callbacks(b), agent.ran, await b._r.xlen(CONFIG["tasks_stream"])

    sent, ran, left = asyncio.run(go())
    assert sent == [result()] and ran == ["d-1"] and left == 0  # run once, published once the bus was back


def test_worker_shutdown_cancels_its_tasks():
    class Idle:
        async def take(self, consumer, count, block_ms):
            await asyncio.sleep(0.01)
            return []

        async def ensure_group(self):
            pass

        async def sweep(self):
            return 0

    async def go():
        cfg = {"workers": 1, "bus": {**CONFIG, "retry_backoff_secs": [0.01], "block_ms": 10, "sweep_secs": 60}}
        w = Worker(Idle(), FixedAgent(result()), cfg=cfg)  # type: ignore[arg-type]
        running = asyncio.create_task(w.run_forever())
        await asyncio.sleep(0.05)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        return w._tasks

    assert asyncio.run(go()) == set()
