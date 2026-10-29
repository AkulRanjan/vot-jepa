"""The gateway's System 2 bridge on fakeredis (unit tests; tests/integration/test_system2.py uses real Valkey)."""
import asyncio
import json

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from services.agent.bus import CONFIG
from services.gateway.bot import CFG as GATEWAY
from services.gateway.system2 import DelegateFrame, System2Bridge
from tests.test_agent_bus import bus, callbacks, result
from tests.test_gateway import session

CFG = {**GATEWAY["system2"], "poll_ms": 50, "slow_notice_secs": 0.3, "quiet_secs": 0.1, "speak_timeout_secs": 0.3}
LINES = GATEWAY["system2_lines"]


def bridge(s, b, **cfg):
    return System2Bridge(s, b, {**CFG, **cfg}, LINES, "push")


def spoken(down) -> list[str]:
    return [f.text for f in down if isinstance(f, TTSSpeakFrame)]


def run(s, b, frames, publish_after: float | None = None, summary="It is 30.", **cfg):
    """Runs the bridge; optionally publishes a result for the call while it runs."""
    async def go():
        async def publish():
            await asyncio.sleep(publish_after or 0)
            await b._r.xadd(CONFIG["results_prefix"] + "s-1",
                            {"result": json.dumps({**result(), "spoken_summary": summary})})
        publisher = asyncio.create_task(publish()) if publish_after is not None else None
        down, _ = await run_test(bridge(s, b, **cfg), frames_to_send=frames)
        if publisher:
            await publisher
        await s.flush()
        return down
    return asyncio.run(go())


def events(s) -> list[str]:
    return [e["event"] for e in s.events.all()]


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
    assert "delegate.submitted" in events(s)


def test_results_are_spoken_between_turns_never_over_the_user(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [UserStartedSpeakingFrame(), SleepFrame(0.5)], publish_after=0.15)
    assert spoken(down) == []  # the user is talking: wait; then the call ends, so it goes to the callback
    assert asyncio.run(callbacks(b)) == [result()]

    s2, b2 = session(tmp_path / "2"), bus()
    down = run(s2, b2, [UserStartedSpeakingFrame(), SleepFrame(0.3), UserStoppedSpeakingFrame(), SleepFrame(0.5)],
               publish_after=0.15, speak_timeout_secs=5)  # no transport here, so no bot-speaking frames
    assert spoken(down) == ["It is 30."]


def test_a_result_counts_as_delivered_only_once_the_bot_finished_saying_it(tmp_path):
    s, b = session(tmp_path), bus()
    frames = [SleepFrame(0.4),  # the result arrives and is pushed to the TTS
              BotStartedSpeakingFrame(), InterruptionFrame(),  # the user cuts it off: back in the queue
              BotStoppedSpeakingFrame(), SleepFrame(0.4),  # said again at the next quiet moment
              BotStartedSpeakingFrame(), BotStoppedSpeakingFrame(), SleepFrame(0.2)]
    down = run(s, b, frames, publish_after=0)
    assert spoken(down) == ["It is 30.", "It is 30."]
    assert events(s).count("delegate.spoken") == 1
    assert asyncio.run(b.spoken("d-1")) and asyncio.run(callbacks(b)) == []  # delivered: no callback


def test_a_claimed_result_cut_off_by_the_hang_up_goes_to_the_callback(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [SleepFrame(0.4), BotStartedSpeakingFrame(), SleepFrame(0.1)], publish_after=0)
    assert spoken(down) == ["It is 30."]  # pushed, but the call ended before the bot finished it
    assert asyncio.run(callbacks(b)) == [result()] and "delegate.callback" in events(s)


def test_long_results_go_to_the_tts_one_sentence_at_a_time(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [SleepFrame(0.4)], publish_after=0, summary="It is 30. Want the working? Just ask!")
    assert spoken(down) == ["It is 30.", "Want the working?", "Just ask!"]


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


class Down:
    async def submit(self, task):
        raise ConnectionError("valkey down")

    async def set_live(self, session_id):
        raise ConnectionError("valkey down")

    async def results(self, *a, **kw):
        raise ConnectionError("valkey down")

    async def clear_live(self, session_id):
        raise ConnectionError("valkey down")


def test_no_system2_or_a_failed_submit_is_said_out_loud(tmp_path):
    s = session(tmp_path)
    assert spoken(run(s, None, [DelegateFrame(goal="look something up"), SleepFrame(0.2)])) == \
        [LINES["unavailable"]["en"]]
    s2 = session(tmp_path / "2")
    down = run(s2, Down(), [DelegateFrame(goal="look something up"), SleepFrame(0.3)])
    assert spoken(down) == [LINES["unavailable"]["en"]]
    assert "delegate.failed" in events(s2)


def test_a_result_for_a_task_the_caller_heard_fail_is_not_spoken(tmp_path):
    s, b = session(tmp_path), bus()

    class SlowSubmit:  # the write lands, but too late: the caller already heard "I can't"
        def __getattr__(self, name):
            return getattr(b, name)

        async def submit(self, task):
            await asyncio.sleep(1.0)

    async def go():
        br = bridge(s, SlowSubmit(), submit_timeout_secs=0.05)

        async def late_result():
            await asyncio.sleep(0.3)
            [task_id] = br._abandoned
            await b._r.xadd(CONFIG["results_prefix"] + "s-1", {"result": json.dumps(result(task_id))})
        down, _ = await asyncio.gather(
            run_test(br, frames_to_send=[DelegateFrame(goal="x"), SleepFrame(0.8)]), late_result())
        await s.flush()
        return down[0]

    down = asyncio.run(go())
    assert spoken(down) == [LINES["unavailable"]["en"]] and "delegate.discarded" in events(s)


def test_a_slow_task_gets_one_still_working_notice(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [DelegateFrame(goal="plan my week"), SleepFrame(1.0)])
    assert spoken(down) == [LINES["slow"]["en"]]


def test_no_result_by_the_gateway_deadline_is_a_spoken_failure(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [DelegateFrame(goal="plan my week"), SleepFrame(0.8)], deadline_secs=0.2,
               deadline_grace_secs=0.1, slow_notice_secs=60)
    assert spoken(down) == [LINES["failed"]["en"]] and "delegate.overdue" in events(s)


def test_a_result_the_tts_never_starts_saying_is_tried_twice_then_called_back(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [SleepFrame(1.2)], publish_after=0, speak_timeout_secs=0.2)
    assert spoken(down) == ["It is 30.", "It is 30."] and "delegate.unspoken" in events(s)
    assert asyncio.run(callbacks(b)) == [result()]
