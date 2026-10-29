"""System 2 tools: the sandbox's docker command and the Wikipedia tools against a stand-in API (unit tests;
tests/integration/test_system2.py runs real Docker and the real API)."""
import asyncio
import json

import httpx
import pytest

from services.agent.sandbox import RunResult, docker_args
from services.agent.tools import Toolbox, ToolError
from services.agent.worker import CFG


def test_sandbox_has_no_network_no_mounts_and_no_privileges():
    args = docker_args(CFG["sandbox"], "va-sandbox-x")
    joined = " ".join(args)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--user 65534:65534", "--pids-limit", "--memory", "--cpus", "--rm"):
        assert flag in joined
    assert not any(a in ("-v", "--volume", "--mount", "--privileged") or a.startswith("--volume=") for a in args)
    assert "@sha256:" in CFG["sandbox"]["image"]  # pinned, like every image
    assert args[-3:] == ["python", "-I", "-"]  # the code comes on stdin


class Sandbox:
    def __init__(self, result):
        self.result = result

    async def run(self, code):
        return self.result


def toolbox(handler=None, sandbox_result: RunResult | None = None):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler or (lambda r: httpx.Response(404))))
    return Toolbox(CFG, sandbox=Sandbox(sandbox_result or RunResult(0, "4\n", "", False)), http=http)


@pytest.mark.parametrize("result, error", [(RunResult(1, "", "NameError: x", False), "NameError"),
                                           (RunResult(None, "", "", True), "ran out of time")])
def test_run_python_failures_are_tool_errors(result, error):
    with pytest.raises(ToolError, match=error):
        asyncio.run(toolbox(sandbox_result=result).run_python({"code": "x"}, "en-US"))


def test_run_python_returns_what_the_program_printed():
    assert json.loads(asyncio.run(toolbox().run_python({"code": "print(4)"}, "en-US")))["stdout"] == "4\n"


def wikipedia(request: httpx.Request) -> httpx.Response:
    q = dict(request.url.params)
    assert request.url.host in ("en.wikipedia.org", "es.wikipedia.org")
    if q.get("list") == "search":
        hits = [] if q["srsearch"] == "zzzz" else [{"title": "Canberra", "snippet": "the <span>capital</span> &amp; x"}]
        return httpx.Response(200, json={"query": {"search": hits}})
    if q["titles"] == "Nowhere":
        return httpx.Response(200, json={"query": {"pages": [{"title": "Nowhere", "missing": True}]}})
    return httpx.Response(200, json={"query": {"pages": [{"title": q["titles"], "extract": "Canberra is the "
                                                          "capital city of Australia." * 1000}]}})


def test_web_search_and_read_page():
    tb = toolbox(wikipedia)
    hits = json.loads(asyncio.run(tb.web_search({"query": "capital of Australia"}, "en-US")))
    assert hits == [{"title": "Canberra", "snippet": "the capital & x"}]
    page = json.loads(asyncio.run(tb.read_page({"title": "Canberra"}, "en-US")))
    assert page["url"] == "https://en.wikipedia.org/wiki/Canberra"
    assert len(page["text"]) == CFG["web"]["page_max_chars"]
    assert json.loads(asyncio.run(tb.read_page({"title": "Canberra", "language": "es"}, "en-US")))["url"] \
        .startswith("https://es.wikipedia.org/")


@pytest.mark.parametrize("call, error", [
    (lambda tb: tb.web_search({"query": "zzzz"}, "en-US"), "no results"),
    (lambda tb: tb.read_page({"title": "Nowhere"}, "en-US"), "no page"),
    (lambda tb: tb.web_search({"query": "x", "language": "de"}, "en-US"), "language must be one of"),
])
def test_web_tool_errors(call, error):
    with pytest.raises(ToolError, match=error):
        asyncio.run(call(toolbox(wikipedia)))


def test_web_tools_retry_transient_errors():
    calls = []

    def flaky(request):
        calls.append(1)
        return httpx.Response(503) if len(calls) < 3 else wikipedia(request)

    hits = json.loads(asyncio.run(toolbox(flaky).web_search({"query": "x"}, "en-US")))
    assert hits and len(calls) == 3


def test_a_refused_wikipedia_request_says_what_to_configure():
    with pytest.raises(ToolError, match="agent.web.user_agent"):
        asyncio.run(toolbox(lambda r: httpx.Response(403)).web_search({"query": "x"}, "en-US"))
