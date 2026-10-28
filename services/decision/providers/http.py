"""The gateway's client for the decision service (HTTP/JSON). Wrap it in with_timeout_fallback like any provider."""
from dataclasses import asdict

import httpx

from services.decision.provider import Decision, DecisionRequest


class HttpDecisionProvider:
    name = "http"

    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None):
        self._client = client or httpx.AsyncClient(base_url=base_url)

    async def decide(self, req: DecisionRequest, timeout_ms: int) -> Decision:
        r = await self._client.post("/decide", json=asdict(req), timeout=timeout_ms / 1000)
        r.raise_for_status()
        return Decision(**r.json())

    async def aclose(self) -> None:
        await self._client.aclose()
