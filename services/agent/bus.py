"""The System 1 <-> System 2 bus (playbook connection map: a task queue, results back on the same bus), on
Valkey streams. The gateway and the agent both use this module; key names and limits live in config.yaml.

Delivery is at-least-once to the stream and exactly-once to the caller:
  - the agent may publish a task's result more than once (a reclaimed task, a retry after a bus error); that is
    harmless, because only one deliverer can claim a task (SET NX delivered:<task> = owner);
  - the deliverer is the gateway holding the call (it speaks the result), or the callback path once the call has
    ended. The owner is stored, so a gateway that claimed a result and then hung up can still hand it to the callback;
  - the gateway marks a call not live *before* draining what it has not spoken, and the agent checks liveness
    *after* publishing, so a result published around hang-up is always seen by one of the two;
  - a result left for a live call is recorded in a sorted set that every worker sweeps, so it still reaches the
    callback if the gateway dies or the worker restarts.
"""
import json
import time
from pathlib import Path
from typing import Any

import yaml
from redis.asyncio import Redis

CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf-8"))["agent"]["bus"]
CALLBACK_OWNER = "callback"


class DelegateBus:
    def __init__(self, redis: Redis, cfg: dict[str, Any] = CONFIG):
        self._r: Any = redis  # redis-py's types do not follow decode_responses=True
        self._c = cfg

    @classmethod
    def connect(cls, url: str | None = None, cfg: dict[str, Any] = CONFIG) -> "DelegateBus":
        # redis-py's default socket timeout (5 s) would cut blocking reads short; ours stays above block_ms.
        return cls(Redis.from_url(url or cfg["url"], decode_responses=True, socket_timeout=cfg["socket_timeout_secs"],
                                  socket_connect_timeout=cfg["connect_timeout_secs"],
                                  health_check_interval=cfg["health_check_secs"]), cfg)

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

    async def take(self, consumer: str, count: int, block_ms: int) -> list[tuple[str, dict[str, Any] | None]]:
        """Tasks for this consumer: first any a dead consumer left pending too long, then new ones. An entry that
        is not a task comes back as None, for the worker to drop."""
        _, stale, _ = await self._r.xautoclaim(self._c["tasks_stream"], self._c["group"], consumer,
                                               min_idle_time=self._c["reclaim_idle_secs"] * 1000, count=count)
        entries = stale or [e for _, es in await self._r.xreadgroup(
            self._c["group"], consumer, {self._c["tasks_stream"]: ">"}, count=count, block=block_ms) for e in es]
        return [(mid, _parse(fields, "task")) for mid, fields in entries]

    async def done(self, message_id: str) -> None:
        """Ack and delete, in one transaction: the task's text (user speech) does not stay in the stream."""
        async with self._r.pipeline(transaction=True) as tx:
            tx.xdel(self._c["tasks_stream"], message_id)
            tx.xack(self._c["tasks_stream"], self._c["group"], message_id)
            await tx.execute()

    # --- results (agent -> gateway, or callback) ---

    async def publish(self, task: dict[str, Any], result: dict[str, Any]) -> str:
        """'spoken' (left for the live call) or 'callback' (the call has ended). Safe to repeat."""
        stream = self._c["results_prefix"] + task["session_id"]
        await self._r.xadd(stream, {"result": json.dumps(result)}, maxlen=self._c["stream_maxlen"])
        await self._r.expire(stream, self._c["results_ttl_secs"])
        if await self.is_live(task["session_id"]):
            async with self._r.pipeline(transaction=True) as tx:  # data and index together
                tx.hset(self._c["awaiting_key"] + ":data", task["task_id"], json.dumps(
                    {"session_id": task["session_id"], "channel": task["callback_channel"], "result": result}))
                tx.zadd(self._c["awaiting_key"], {task["task_id"]: time.time()})
                await tx.execute()
            return "spoken"
        await self.callback(task["session_id"], result, task["callback_channel"])
        return "callback"

    async def results(self, session_id: str, after: str, block_ms: int | None) -> list[tuple[str, dict[str, Any]]]:
        """Results after stream id `after`; block_ms None returns at once."""
        got = await self._r.xread({self._c["results_prefix"] + session_id: after}, block=block_ms)
        return [(mid, r) for _, entries in got for mid, f in entries if (r := _parse(f, "result")) is not None]

    async def claim(self, task_id: str, owner: str) -> bool:
        """True for exactly one deliverer of this task's result."""
        return bool(await self._r.set(self._c["delivered_prefix"] + task_id, owner, nx=True,
                                      ex=self._c["key_ttl_secs"]))

    async def owner(self, task_id: str) -> str | None:
        return await self._r.get(self._c["delivered_prefix"] + task_id)

    async def mark_spoken(self, task_id: str) -> None:
        await self._r.set(self._c["spoken_prefix"] + task_id, 1, ex=self._c["key_ttl_secs"])

    async def spoken(self, task_id: str) -> bool:
        return bool(await self._r.exists(self._c["spoken_prefix"] + task_id))

    async def callback(self, session_id: str, result: dict[str, Any], channel: str, owner: str | None = None) -> bool:
        """Queues the result for a phone callback or push, once, unless it was spoken or a live gateway is speaking
        it. `owner`: the gateway that claimed it and could not finish saying it hands it over.
        shortcut: nothing consumes delegate:callbacks yet; wire Twilio outbound calls and push per channel."""
        task_id = result["task_id"]
        if await self.spoken(task_id):
            return False
        await self.claim(task_id, CALLBACK_OWNER)  # takes it if nobody had
        if await self.owner(task_id) not in (CALLBACK_OWNER, owner):
            return False
        if not await self._r.set(self._c["called_back_prefix"] + task_id, 1, nx=True, ex=self._c["key_ttl_secs"]):
            return False
        oldest = int((time.time() - self._c["callbacks_ttl_secs"]) * 1000)
        # Exact trimming: approximate (~) only drops whole stream nodes, so a small stream would never shrink.
        await self._r.xadd(self._c["callbacks_stream"], {"session_id": session_id, "channel": channel,
                                                         "result": json.dumps(result)}, minid=oldest,
                           approximate=False)
        await self._r.expire(self._c["callbacks_stream"], self._c["callbacks_ttl_secs"])
        return True

    async def sweep(self) -> int:
        """Results left for a live call that is no longer live (the gateway died, or never drained) go to the
        callback; delivered ones are forgotten. Returns how many went to the callback."""
        sent = 0
        due = await self._r.zrangebyscore(self._c["awaiting_key"], "-inf", time.time() - self._c["sweep_after_secs"])
        for task_id in due:
            data = await self._r.hget(self._c["awaiting_key"] + ":data", task_id)
            entry = _parse({"e": data} if data else None, "e")
            if entry is not None and not await self.spoken(task_id):
                if await self.is_live(entry["session_id"]):
                    continue  # still live and not spoken yet: check again next sweep
                # The call ended unspoken (or its gateway died holding the claim): hand it to the callback.
                sent += await self.callback(entry["session_id"], entry["result"], entry["channel"],
                                            owner=await self.owner(task_id))
            async with self._r.pipeline(transaction=True) as tx:  # data and index go together
                tx.hdel(self._c["awaiting_key"] + ":data", task_id)
                tx.zrem(self._c["awaiting_key"], task_id)
                await tx.execute()
        return sent

    # --- call liveness (gateway) ---

    async def set_live(self, session_id: str) -> None:
        await self._r.set(self._c["live_prefix"] + session_id, 1, px=int(self._c["live_ttl_secs"] * 1000))

    async def clear_live(self, session_id: str) -> None:
        await self._r.delete(self._c["live_prefix"] + session_id)

    async def is_live(self, session_id: str) -> bool:
        return bool(await self._r.exists(self._c["live_prefix"] + session_id))


def _parse(fields: dict[str, str] | None, key: str) -> dict[str, Any] | None:
    try:
        value = json.loads((fields or {})[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None
