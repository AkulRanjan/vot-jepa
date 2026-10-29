"""The gateway's System 2 bridge on fakeredis (unit tests; tests/integration/test_system2.py uses real Valkey)."""
import asyncio
import json

from pipecat.frames.frames import TTSSpeakFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame
from pipecat.tests.utils import SleepFrame, run_test

from services.agent.bus import CONFIG
from services.gateway.bot import CFG as GATEWAY
from services.gateway.system2 import DelegateFrame, System2Bridge
from tests.test_agent_bus import bus, callbacks, result
from tests.test_gateway import session

CFG = {**GATEWAY["system2"], "poll_ms": 50, "slow_notice_secs": 0.3}
LINES = GATEWAY["system2_lines"]


def bridge(s, b):
    return System2Bridge(s, b, CFG, LINES, "push")


def spoken(down) -> list[str]:
    return [f.text for f in down if isinstance(f, TTSSpeakFrame)]


def run(s, b, frames):
    async def go():
        down, _ = await run_test(bridge(s, b), frames_to_send=frames)
        await s.flush()
        return down
    return asyncio.run(go())


def test_a_delegate_turn_becomes_a_task_and_the_call_goes_on(tmp_path):
    s, b = session(tmp_path), bus()
    s.turn, s.transcript = 3, "what's 12% of 250"
    down = run(s, b, [DelegateFrame(goal=s.transcript), SleepFrame(0.2)])
    assert not any(isinstance(f, DelegateFrame) for f in down)  # consumed by the bridge

    async def tasks():
        return [json.loads(f["task"]) for _, f in await b._r.xrange(CONFIG["tasks_stream"])]
    [t] = asyncio.run(tasks())
    assert (t["session_id"], t["turn_id"], t["goal"], t["language"], t["callback_channel"]) == \
        ("s-1", "t-3", "what's 12% of 250", "en-US", "push")
    assert "delegate.submitted" in [e["event"] for e in s.events.all()]


def run_publishing(s, b, frames, after_secs=0.15):
    """Runs the bridge and publishes a result for the call while it runs."""
    async def go():
        async def publish():
            await asyncio.sleep(after_secs)
            await b._r.xadd(CONFIG["results_prefix"] + "s-1", {"result": json.dumps(result())})
        publisher = asyncio.create_task(publish())
        down, _ = await run_test(bridge(s, b), frames_to_send=frames)
        await publisher
        await s.flush()
        return down
    return asyncio.run(go())


def test_results_are_spoken_between_turns_never_over_the_user(tmp_path):
    s, b = session(tmp_path), bus()
    down = run_publishing(s, b, [UserStartedSpeakingFrame(), SleepFrame(0.5)])
    assert spoken(down) == []  # the user is talking: wait; then the call ends, so it goes to the callback
    assert asyncio.run(callbacks(b)) == [result()]

    s2, b2 = session(tmp_path / "2"), bus()
    down = run_publishing(s2, b2, [UserStartedSpeakingFrame(), SleepFrame(0.3), UserStoppedSpeakingFrame(),
                                   SleepFrame(0.5)])
    assert spoken(down) == ["It is 30."] and asyncio.run(callbacks(b2)) == []
    assert "delegate.spoken" in [e["event"] for e in s2.events.all()]


def test_the_call_is_marked_live_and_not_live_at_hang_up(tmp_path):
    s, b = session(tmp_path), bus()

    async def go():
        async def check():
            await asyncio.sleep(0.15)
            return await b.is_live("s-1")
        during = asyncio.create_task(check())
        await run_test(bridge(s, b), frames_to_send=[SleepFrame(0.3)])
        return await during, await b.is_live("s-1")

    # Cleared at hang-up, so the agent sends any later result to the callback.
    assert asyncio.run(go()) == (True, False)


def test_no_system2_or_a_failed_submit_is_said_out_loud(tmp_path):
    s = session(tmp_path)
    s.transcript = "look something up"
    assert spoken(run(s, None, [DelegateFrame(goal="look something up"), SleepFrame(0.2)])) == \
        [LINES["unavailable"]["en"]]

    class Down:
        async def submit(self, task):
            raise ConnectionError("valkey down")

        async def set_live(self, session_id):
            raise ConnectionError("valkey down")

        async def results(self, *a):
            raise ConnectionError("valkey down")

        async def clear_live(self, session_id):
            raise ConnectionError("valkey down")

    s2 = session(tmp_path / "2")
    down = run(s2, Down(), [DelegateFrame(goal="look something up"), SleepFrame(0.3)])
    assert spoken(down) == [LINES["unavailable"]["en"]]
    assert "delegate.failed" in [e["event"] for e in s2.events.all()]


def test_a_slow_task_gets_one_still_working_notice(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [DelegateFrame(goal="plan my week"), SleepFrame(1.0)])
    assert spoken(down) == [LINES["slow"]["en"]]
