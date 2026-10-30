"""The gateway's System 2 bridge on fakeredis (unit tests; tests/integration/test_system2.py uses real Valkey)."""
import asyncio
import json

from pipecat.frames.frames import (
    BotSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    InterruptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test

from services.agent.bus import CONFIG
from services.gateway.bot import CFG as GATEWAY
from services.gateway.system2 import DelegateFrame, PlaybackProbe, PlayedMarker, System2Bridge
from tests.test_agent_bus import bus, callbacks, result
from tests.test_gateway import session

CFG = {**GATEWAY["system2"], "poll_ms": 50, "slow_notice_secs": 0.3, "quiet_secs": 0.1, "speak_timeout_secs": 0.3}
LINES = GATEWAY["system2_lines"]


def bridge(s, b, audio_feedback=False, **cfg):
    return System2Bridge(s, b, {**CFG, **cfg}, LINES, "push", audio_feedback=audio_feedback)


def spoken(down) -> list[str]:
    return [f.text for f in down if isinstance(f, TTSSpeakFrame)]


def said(down) -> str:
    return " ".join(spoken(down))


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
    assert said(run(s, None, [DelegateFrame(goal="look something up"), SleepFrame(0.2)])) == \
        LINES["unavailable"]["en"]
    s2 = session(tmp_path / "2")
    down = run(s2, Down(), [DelegateFrame(goal="look something up"), SleepFrame(0.5)])
    assert said(down) == LINES["unavailable"]["en"]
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
    assert said(down) == LINES["unavailable"]["en"] and "delegate.discarded" in events(s)


def test_a_slow_task_gets_one_still_working_notice(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [DelegateFrame(goal="plan my week"), SleepFrame(1.0)])
    assert said(down) == LINES["slow"]["en"]


def test_no_result_by_the_gateway_deadline_is_a_spoken_failure(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [DelegateFrame(goal="plan my week"), SleepFrame(0.8)], deadline_secs=0.2,
               deadline_grace_secs=0.1, slow_notice_secs=60)
    assert said(down) == LINES["failed"]["en"] and "delegate.overdue" in events(s)


def test_a_result_the_tts_never_says_is_tried_max_speak_attempts_times_then_called_back(tmp_path):
    s, b = session(tmp_path), bus()
    down = run(s, b, [SleepFrame(1.6)], publish_after=0, speak_timeout_secs=0.2)
    assert spoken(down) == ["It is 30."] * CFG["max_speak_attempts"] and "delegate.unspoken" in events(s)
    assert asyncio.run(callbacks(b)) == [result()]


def test_a_result_for_a_task_the_caller_heard_fail_is_never_called_back(tmp_path):
    s, b = session(tmp_path), bus()

    async def go():
        br = bridge(s, b, deadline_secs=0.05, deadline_grace_secs=0.05, slow_notice_secs=60)
        down, _ = await run_test(br, frames_to_send=[DelegateFrame(goal="x"), SleepFrame(0.4)])
        await s.flush()
        [task_id] = br._abandoned
        # The agent finishes after the caller heard "I couldn't finish that" and hung up.
        t = {"task_id": task_id, "session_id": "s-1", "callback_channel": "push"}
        outcome = await b.publish(t, result(task_id))
        return outcome, await callbacks(b), await b.spoken(task_id)

    outcome, sent, settled = asyncio.run(go())
    assert outcome == "callback" and sent == [] and settled


def test_the_gateway_deadline_holds_while_valkey_is_down(tmp_path):
    class DownAfterSubmit(Down):
        async def submit(self, task):
            return "1-0"

        async def mark_spoken(self, task_id):
            raise ConnectionError("valkey down")

    s = session(tmp_path)
    down = run(s, DownAfterSubmit(), [DelegateFrame(goal="x"), SleepFrame(0.8)], deadline_secs=0.1,
               deadline_grace_secs=0.1, slow_notice_secs=60)
    assert said(down) == LINES["failed"]["en"]



class FakeOutput(FrameProcessor):
    """Stands in for TTS + output transport, the way Pipecat 1.14 orders them: speech is played one request at a
    time (bot-speaking frames go upstream, sent every 0.05 s here), a marker comes out only after the audio queued
    before it, an interruption drops everything interruptible that is still queued, and text in `fail` makes the
    TTS report an error instead of audio."""

    def __init__(self, play_secs=0.2, fail=(), **kwargs):
        super().__init__(**kwargs)
        self._play, self._fail = play_secs, set(fail)
        self._queue: asyncio.Queue = asyncio.Queue()
        self._task = None

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, TTSSpeakFrame | PlayedMarker):
            if self._task is None:
                self._task = self.create_task(self._player())
            await self._queue.put(frame)
            return
        if isinstance(frame, InterruptionFrame):
            kept = [f for f in self._drain() if not f.interruptible]
            for f in kept:
                self._queue.put_nowait(f)
        await self.push_frame(frame, direction)

    def _drain(self):
        out = []
        while not self._queue.empty():
            out.append(self._queue.get_nowait())
        return out

    async def _player(self):
        while True:
            f = await self._queue.get()
            if isinstance(f, PlayedMarker):
                await self.push_frame(f)
                continue
            await self.push_frame(f)  # so the test sees what was said
            if f.text in self._fail:
                await self.push_frame(ErrorFrame(error="TTS failed"), FrameDirection.UPSTREAM)
                continue
            await self.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
            for _ in range(int(self._play / 0.05)):
                await asyncio.sleep(0.05)
                await self.push_frame(BotSpeakingFrame(), FrameDirection.UPSTREAM)
            await self.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)

    async def cleanup(self):
        await super().cleanup()
        if self._task:
            await self.cancel_task(self._task)


def call(s, b, frames, publish_after=None, summary="It is 30.", play_secs=0.2, fail=(), **cfg):
    """The bridge in a small pipeline with a fake output and the real probe."""
    async def go():
        br = bridge(s, b, audio_feedback=True, **cfg)
        pipeline = Pipeline([br, FakeOutput(play_secs, fail), PlaybackProbe(br.played)])

        async def publish():
            await asyncio.sleep(publish_after or 0)
            await b._r.xadd(CONFIG["results_prefix"] + "s-1",
                            {"result": json.dumps({**result(), "spoken_summary": summary})})
        publisher = asyncio.create_task(publish()) if publish_after is not None else None
        down, _ = await run_test(pipeline, frames_to_send=frames)
        if publisher:
            await publisher
        await s.flush()
        return down, br
    return asyncio.run(go())


def test_a_result_counts_as_delivered_once_it_has_been_played(tmp_path):
    s, b = session(tmp_path), bus()
    down, _ = call(s, b, [SleepFrame(1.0)], publish_after=0, summary="It is 30. Want the working?")
    assert spoken(down) == ["It is 30.", "Want the working?"]
    assert events(s).count("delegate.spoken") == 1 and asyncio.run(b.spoken("d-1"))
    assert asyncio.run(callbacks(b)) == []


def test_a_result_cut_off_mid_way_is_said_again_and_delivered_once(tmp_path):
    s, b = session(tmp_path), bus()
    down, _ = call(s, b, [SleepFrame(0.45), InterruptionFrame(), SleepFrame(1.6)], publish_after=0,
                   summary="It is 30. Want the working?", play_secs=0.3)
    assert spoken(down)[-2:] == ["It is 30.", "Want the working?"] and spoken(down).count("It is 30.") == 2
    assert events(s).count("delegate.spoken") == 1


def test_other_speech_in_flight_is_played_before_a_result(tmp_path):
    """The filler (or a Talker reply) on its way to the TTS keeps the bridge waiting until it has been played,
    however slow the TTS is, so its audio is never taken for the result's."""
    s, b = session(tmp_path), bus()
    down, _ = call(s, b, [TTSSpeakFrame("Give me a second."), SleepFrame(1.2)], publish_after=0, play_secs=0.4)
    assert spoken(down) == ["Give me a second.", "It is 30."]
    assert events(s).count("delegate.spoken") == 1


def test_a_result_the_tts_fails_on_is_retried_then_called_back(tmp_path):
    s, b = session(tmp_path), bus()
    down, _ = call(s, b, [SleepFrame(1.0)], publish_after=0, fail={"It is 30."})
    assert spoken(down) == ["It is 30."] * CFG["max_speak_attempts"] and "delegate.unspoken" in events(s)
    assert asyncio.run(callbacks(b)) == [result()] and not asyncio.run(b.spoken("d-1"))


def test_recording_waits_for_the_notice_to_be_played_in_full(tmp_path):
    s, b = session(tmp_path), bus()

    async def go(fail):
        br = bridge(s, b, audio_feedback=True)
        br.say_notice(GATEWAY["recording_notice"]["en"])
        pipeline = Pipeline([br, FakeOutput(0.2, fail), PlaybackProbe(br.played)])
        await run_test(pipeline, frames_to_send=[InterruptionFrame(), SleepFrame(0.6)])  # cannot cut it off
        await s.flush()

    asyncio.run(go(fail=()))
    assert s.notice_done and "notice.played" in events(s)
    s2 = session(tmp_path / "2")
    s, b = s2, bus()
    asyncio.run(go(fail={GATEWAY["recording_notice"]["en"]}))
    assert not s.notice_done and "notice.failed" in events(s)  # nothing is recorded in this call
