"""Per-call language and the Talker's failure behaviour. The completion streams are stand-ins (unit tests)."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from pipecat.frames.frames import TTSSpeakFrame

from services.gateway import bot
from services.gateway.replay import replay
from services.talker.client import CONFIG, Talker
from tests.test_gateway import decide_turn, session

AUDIO = Path(__file__).parent / "integration" / "audio" / "send_message_en.wav"


@pytest.mark.parametrize("requested, expected", [
    ("es-MX", "es-US"), ("es", "es-US"), ("EN", "en-US"), ("en-GB", "en-US"),
    ("fr-FR", None), ("de", None), ("", None), (None, None), (7, None),
])
def test_call_language_matches_enabled_languages_only(requested, expected):
    assert bot.call_language(requested) == expected


def test_open_session_takes_the_language_from_the_call(tmp_path):
    spanish = asyncio.run(bot.open_session({"language": "es-MX"}, var_dir=tmp_path))
    unknown = asyncio.run(bot.open_session({"language": "de-DE"}, var_dir=tmp_path))
    assert (spanish.language, unknown.language) == ("es-US", bot.CFG["default_language"])


def test_call_body_prefers_twilio_stream_parameters():
    twilio = SimpleNamespace(call_data=SimpleNamespace(body={"language": "es-US"}), body=None)
    webrtc = SimpleNamespace(call_data=None, body={"language": "en-US"})
    assert bot.call_body(twilio) == {"language": "es-US"}  # type: ignore[arg-type]
    assert bot.call_body(webrtc) == {"language": "en-US"}  # type: ignore[arg-type]


def test_replay_refuses_a_language_that_is_not_enabled(tmp_path):
    with pytest.raises(ValueError, match="not enabled"):
        asyncio.run(replay(AUDIO, tmp_path, language="fr-FR"))


def test_talker_prompt_names_the_call_language():
    async def no_line(failed):
        return None
    assert "{language}" in CONFIG["system_prompt"]
    assert "es-US" in bot.build_talker("es-US", no_line)._settings.system_instruction


class Stream:
    def __init__(self, chunks: list[str], delay: float = 0.0, error: Exception | None = None):
        self.chunks, self.delay, self.error, self.closed = chunks, delay, error, False

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(self.delay)
        if not self.chunks:
            raise StopAsyncIteration
        return self.chunks.pop(0)

    async def close(self):
        self.closed = True


def talker_with(monkeypatch, attempts: list, stall_secs: float = 0.05):
    """A Talker whose underlying completion calls return (or raise) `attempts` in order."""
    stalls: list[bool] = []
    pushed: list = []

    async def fake_completions(self, context):
        a = attempts.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    async def on_stall(failed: bool):
        stalls.append(failed)
        return "Sorry." if failed else "One moment."

    monkeypatch.setattr("pipecat.services.openai.llm.OpenAILLMService.get_chat_completions", fake_completions)
    talker = Talker(stall_secs=stall_secs, on_stall=on_stall, api_key="x", base_url="http://127.0.0.1:9/v1",
                    settings=Talker.Settings(model="m", temperature=0.0, system_instruction="s"))

    async def record(frame, direction=None):
        pushed.append(frame)
    monkeypatch.setattr(talker, "push_frame", record)
    return talker, stalls, pushed


async def drain(stream) -> list[str]:
    return [chunk async for chunk in stream]


def test_talker_says_one_moment_and_retries_once_when_the_first_token_is_late(monkeypatch):
    slow, fast = Stream(["late"], delay=1.0), Stream(["a", "b"])
    talker, stalls, pushed = talker_with(monkeypatch, [slow, fast])
    chunks = asyncio.run(drain_completion(talker))
    assert chunks == ["a", "b"] and stalls == [False] and slow.closed
    assert [f.text for f in pushed if isinstance(f, TTSSpeakFrame)] == ["One moment."]


async def drain_completion(talker) -> list[str]:
    return await drain(await talker.get_chat_completions(None))


def test_talker_apologises_when_the_retry_fails_too(monkeypatch):
    down = openai.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions"))
    talker, stalls, pushed = talker_with(monkeypatch, [down, down])
    with pytest.raises(openai.APIConnectionError):
        asyncio.run(drain_completion(talker))
    assert stalls == [False, True]
    assert [f.text for f in pushed] == ["One moment.", "Sorry."]


def test_talker_does_not_retry_a_bad_request(monkeypatch):
    req = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    bad = openai.BadRequestError("bad audio", response=httpx.Response(400, request=req), body=None)
    talker, stalls, pushed = talker_with(monkeypatch, [bad])
    with pytest.raises(openai.BadRequestError):
        asyncio.run(drain_completion(talker))
    assert stalls == [] and pushed == []


@pytest.mark.parametrize("route_kw, failed, expected", [
    ({"action": "ignore"}, False, None),
    ({"needs_system2": True}, False, None),
    ({}, False, "One moment."),
    ({}, True, "Sorry, I'm having trouble right now. Please try again in a moment."),
])
def test_talker_stall_line_follows_the_route(tmp_path, route_kw, failed, expected):
    s = session(tmp_path)

    async def run():
        await decide_turn(s, 1, **route_kw)
        text = await bot.talker_stall(s)(failed)
        await s.flush()
        return text

    assert asyncio.run(run()) == expected
    if expected:
        assert ("talker.failed" if failed else "talker.retried") in [e["event"] for e in s.events.all()]


def test_call_ends_when_no_tts_voice_can_speak(tmp_path):
    from pipecat.frames.frames import EndWorkerFrame

    s = session(tmp_path)
    pushed: list = []

    class Processor:
        async def push_frame(self, frame):
            pushed.append(frame)

    async def go():
        handler = bot.end_call_when_mute(s)
        await handler(Processor(), True)
        await handler(Processor(), False)
        await s.flush()

    asyncio.run(go())
    assert [type(f) for f in pushed] == [EndWorkerFrame]
    assert [e["event"] for e in s.events.all()] == ["tts.down"]


def test_gateway_wide_language_for_clients_that_send_no_body(tmp_path, monkeypatch):
    monkeypatch.setenv("VA_DEFAULT_LANGUAGE", "es-US")
    assert asyncio.run(bot.open_session(None, var_dir=tmp_path)).language == "es-US"
    assert asyncio.run(bot.open_session({"language": "en-US"}, var_dir=tmp_path)).language == "en-US"
    monkeypatch.setenv("VA_DEFAULT_LANGUAGE", "de-DE")  # not enabled: ignored
    assert asyncio.run(bot.open_session(None, var_dir=tmp_path)).language == bot.CFG["default_language"]
