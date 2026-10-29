"""The System 1 <-> System 2 bus (playbook connection map: a task queue, results back on the same bus), on
Valkey streams. The gateway and the agent both use this module; key names and limits live in config.yaml.

Exactly-once delivery without a coordinator:
  - the agent publishes a result once (SET NX done:<task>) to the call's results stream;
  - whoever delivers it first claims it (SET NX delivered:<task>): the gateway, by speaking it while the call is
    live; or the callback path (phone callback / push) once the call has ended;
  - the agent checks the call is still live *after* publishing, and the gateway marks it not live *before* it
    drains what it has not spoken. So a result published around hang-up is always seen by one of the two.
"""
import json
from pathlib import Path
from typing import Any

import yaml
from redis.asyncio import Redis

CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["agent"]["bus"]


class DelegateBus:
    def __init__(self, redis: Redis, cfg: dict[str, Any] = CONFIG):
        self._r: Any = redis  # redis-py's types do not follow decode_responses=True
        self._c = cfg

    @classmethod
    def connect(cls, url: str | None = None, cfg: dict[str, Any] = CONFIG) -> "DelegateBus":
        return cls(Redis.from_url(url or cfg["url"], decode_responses=True), cfg)

    async def aclose(self) -> None:
        await self._r.aclose()

    # --- tasks (gateway -> agent) ---

    async def submit(self, task: dict[str, Any]) -> str:
        return await self._r.xadd(self._c["tasks_stream"], {"task": json.dumps(task)},
                                  maxlen=self._c["stream_maxlen"], approximate=True)

    async def ensure_group(self) -> None:
        try:
            await self._r.xgroup_create(self._c["tasks_stream"], self._c["group"], id="0", mkstream=True)
        except Exception as e:  # BUSYGROUP: it exists already
            if "BUSYGROUP" not in str(e):
                raise

    async def take(self, consumer: str, count: int, block_ms: int) -> list[tuple[str, dict[str, Any]]]:
        """New tasks for this consumer, after any that a dead consumer left pending too long."""
        _, stale, _ = await self._r.xautoclaim(self._c["tasks_stream"], self._c["group"], consumer,
                                               min_idle_time=self._c["reclaim_idle_secs"] * 1000, count=count)
        if stale:
            return [(mid, json.loads(f["task"])) for mid, f in stale if f]
        got = await self._r.xreadgroup(self._c["group"], consumer, {self._c["tasks_stream"]: ">"}, count=count,
                                       block=block_ms)
        return [(mid, json.loads(f["task"])) for _, entries in got for mid, f in entries]

    async def done(self, message_id: str) -> None:
        """Ack and delete: the task's text (user speech) does not stay in the stream."""
        await self._r.xack(self._c["tasks_stream"], self._c["group"], message_id)
        await self._r.xdel(self._c["tasks_stream"], message_id)

    # --- results (agent -> gateway, or callback) ---

    async def publish(self, task: dict[str, Any], result: dict[str, Any]) -> str:
        """'spoken' (left for the live call), 'callback' (the call ended) or 'duplicate' (already published)."""
        if not await self._r.set(self._c["done_prefix"] + task["task_id"], 1, nx=True, ex=self._c["key_ttl_secs"]):
            return "duplicate"
        stream = self._c["results_prefix"] + task["session_id"]
        await self._r.xadd(stream, {"result": json.dumps(result)}, maxlen=self._c["stream_maxlen"])
        await self._r.expire(stream, self._c["results_ttl_secs"])
        if await self.is_live(task["session_id"]):
            return "spoken"
        await self.callback(task["session_id"], result, task["callback_channel"])
        return "callback"

    async def results(self, session_id: str, after: str, block_ms: int | None) -> list[tuple[str, dict[str, Any]]]:
        """Results after stream id `after`; block_ms None returns at once."""
        got = await self._r.xread({self._c["results_prefix"] + session_id: after}, block=block_ms)
        return [(mid, json.loads(f["result"])) for _, entries in got for mid, f in entries]

    async def claim(self, task_id: str) -> bool:
        """True for exactly one deliverer of this task's result."""
        return bool(await self._r.set(self._c["delivered_prefix"] + task_id, 1, nx=True, ex=self._c["key_ttl_secs"]))

    async def delivered(self, task_id: str) -> bool:
        return bool(await self._r.exists(self._c["delivered_prefix"] + task_id))

    async def callback(self, session_id: str, result: dict[str, Any], channel: str) -> bool:
        """Queues the result for a phone callback or push, if nobody delivered it yet.
        shortcut: nothing consumes delegate:callbacks yet; wire Twilio outbound calls and push per channel."""
        if not await self.claim(result["task_id"]):
            return False
        await self._r.xadd(self._c["callbacks_stream"], {"session_id": session_id, "channel": channel,
                                                         "result": json.dumps(result)},
                           maxlen=self._c["stream_maxlen"])
        return True

    # --- call liveness (gateway) ---

    async def set_live(self, session_id: str) -> None:
        await self._r.set(self._c["live_prefix"] + session_id, 1, px=int(self._c["live_ttl_secs"] * 1000))

    async def clear_live(self, session_id: str) -> None:
        await self._r.delete(self._c["live_prefix"] + session_id)

    async def is_live(self, session_id: str) -> bool:
        return bool(await self._r.exists(self._c["live_prefix"] + session_id))
