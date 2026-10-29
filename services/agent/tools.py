"""The tools System 2 may call (playbook: allow-listed, per tenant). The loop adds its own two, choose_skill and
finish. Every handler returns text for the brain; an error comes back as a result marked is_error, never an
exception, so one bad call costs a step, not the task.

web_search / read_page use Wikipedia's API only. shortcut: no general web search or URL fetching (that needs a
search API key, plus an SSRF guard so the agent cannot reach internal services). Add both when a key exists."""
import asyncio
import html
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote

import httpx

from services.agent.brains import ToolSpec
from services.agent.sandbox import DockerSandbox, RunResult, Sandbox

Handler = Callable[[dict[str, Any], str], Awaitable[str]]  # (arguments, call language) -> text for the brain


class ToolError(Exception):
    """A failure the brain should see and can act on (bad arguments, nothing found, the program failed)."""


SPECS = {
    "run_python": ToolSpec("run_python", "Run a short Python 3.13 program (standard library only, no network, no "
                           "files) and return what it printed. Use it for every calculation.",
                           {"type": "object", "additionalProperties": False, "required": ["code"],
                            "properties": {"code": {"type": "string", "minLength": 1, "maxLength": 20000}}}),
    "web_search": ToolSpec("web_search", "Search Wikipedia. Returns page titles with a snippet each.",
                           {"type": "object", "additionalProperties": False, "required": ["query"],
                            "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 300},
                                           "language": {"type": "string", "description": "en, es or fr"}}}),
    "read_page": ToolSpec("read_page", "Read the text of a Wikipedia page by its exact title from web_search.",
                          {"type": "object", "additionalProperties": False, "required": ["title"],
                           "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 300},
                                          "language": {"type": "string", "description": "en, es or fr"}}}),
}


def strip_tags(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text))


class Toolbox:
    def __init__(self, cfg: dict[str, Any], sandbox: Sandbox | None = None,
                 http: httpx.AsyncClient | None = None):
        self._web, self._allowed = cfg["web"], tuple(cfg["tools"])
        self._sandbox = sandbox or DockerSandbox(cfg["sandbox"])
        self._http = http or httpx.AsyncClient(headers={"User-Agent": self._web["user_agent"]},
                                               timeout=self._web["timeout_secs"])
        self.handlers: dict[str, Handler] = {
            "run_python": self.run_python, "web_search": self.web_search, "read_page": self.read_page}
        unknown = set(self._allowed) - self.handlers.keys()
        assert not unknown, f"allow-listed tools with no handler: {unknown}"

    @property
    def specs(self) -> list[ToolSpec]:
        return [SPECS[n] for n in self._allowed]

    async def aclose(self) -> None:
        await self._http.aclose()

    async def run_python(self, args: dict[str, Any], language: str) -> str:
        r: RunResult = await self._sandbox.run(args["code"])
        if r.timed_out:
            raise ToolError("the program ran out of time and was stopped")
        out = {"exit_code": r.exit_code, "stdout": r.stdout, "stderr": r.stderr}
        if r.exit_code != 0:
            raise ToolError(json.dumps(out))
        return json.dumps(out)

    def _api(self, args: dict[str, Any], language: str) -> str:
        lang = (args.get("language") or language).split("-")[0].lower()
        if lang not in self._web["languages"]:
            raise ToolError(f"language must be one of {self._web['languages']}")
        return self._web["api"].format(lang=lang)

    async def _get(self, api: str, params: dict[str, Any]) -> dict[str, Any]:
        """Retries transient failures with backoff (playbook: System 2 -> tools)."""
        tries, backoff = self._web["retries"], self._web["retry_backoff_secs"]
        for attempt in range(tries):
            try:
                r = await self._http.get(api, params={**params, "format": "json", "formatversion": 2})
                if r.status_code == 403:  # Wikimedia's robot policy: the User-Agent must name a reachable operator
                    raise ToolError("Wikipedia refused the request: the operator has to set a contact in "
                                    "agent.web.user_agent (services/agent/config.yaml)")
                if r.status_code not in (429, 500, 502, 503, 504):
                    r.raise_for_status()
                    return r.json()
            except httpx.TransportError:
                if attempt == tries - 1:
                    raise
            await asyncio.sleep(backoff * 2 ** attempt)
        r.raise_for_status()
        return r.json()

    async def web_search(self, args: dict[str, Any], language: str) -> str:
        api = self._api(args, language)
        data = await self._get(api, {"action": "query", "list": "search", "srsearch": args["query"],
                                     "srlimit": self._web["search_results"]})
        hits = [{"title": h["title"], "snippet": strip_tags(h.get("snippet", ""))}
                for h in data.get("query", {}).get("search", [])]
        if not hits:
            raise ToolError("no results; try other words or another language")
        return json.dumps(hits, ensure_ascii=False)

    async def read_page(self, args: dict[str, Any], language: str) -> str:
        api = self._api(args, language)
        data = await self._get(api, {"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                                     "titles": args["title"]})
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or not pages[0].get("extract"):
            raise ToolError("no page with that title; use a title exactly as web_search returned it")
        page = pages[0]
        host = api.split("/w/")[0]
        return json.dumps({"title": page["title"], "url": f"{host}/wiki/{quote(page['title'].replace(' ', '_'))}",
                           "text": page["extract"][: self._web["page_max_chars"]]}, ensure_ascii=False)
