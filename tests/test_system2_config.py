"""Settings that must agree across services/agent and services/gateway (thresholds live in config, so this is
where their relations are checked)."""
from services.agent.bus import CONFIG as BUS
from services.agent.worker import CFG as AGENT
from services.gateway.bot import CFG as GATEWAY


def test_a_task_on_a_live_worker_is_never_reclaimed():
    s2 = GATEWAY["system2"]
    assert BUS["reclaim_idle_secs"] > s2["deadline_secs"] + s2["deadline_grace_secs"]


def test_blocking_reads_end_before_the_socket_times_out():
    assert BUS["block_ms"] / 1000 < BUS["socket_timeout_secs"]
    assert GATEWAY["system2"]["poll_ms"] / 1000 < BUS["socket_timeout_secs"]


def test_the_call_stays_live_between_refreshes():
    assert BUS["live_refresh_secs"] * 3 <= BUS["live_ttl_secs"]


def test_a_page_always_reaches_the_brain_whole():
    assert AGENT["web"]["page_max_chars"] + 500 < AGENT["tool_result_max_chars"]  # 500: JSON keys, title, url
