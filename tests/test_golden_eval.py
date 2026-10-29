import yaml

from evals.golden_eval import ROOT, confirm_safe, gate_failures, score_language

GATES = yaml.safe_load((ROOT / "evals/gates.yaml").read_text("utf-8"))
CONFIRM = frozenset({"send_message"})
ARGS = {"recipient": "Maria", "body": "running late", "channel": "sms"}


def clip(action="confirm", tool="send_message", arguments=ARGS, transcript="text maria i'm running late"):
    return {"id": "c", "language": "en-US", "transcript": transcript, "action": action, "tool": tool,
            "arguments": arguments if tool else {}}


def result(transcript="text maria i'm running late", calls=(), spoken="", decided_tool="send_message", conf=0.9,
           latency=None, provider="open"):
    return {"transcript": transcript, "spoken": spoken, "tool_calls": list(calls),
            "latency_ms": [latency or {"end_to_end": 800.0}],
            "events": [{"event": "turn.decided",
                        "payload": {"tool": decided_tool, "tool_confidence": conf, "provider": provider}}]}


def call(status="needs_confirmation", **args):
    return {"turn": 1, "tool": "send_message", "arguments": {**ARGS, **args}, "status": status}


def test_scores_per_language_slice():
    pairs = [
        (clip(), result(calls=[call()], spoken="Send 'running late' to Maria?")),
        (clip(), result(transcript="text mario i'm running late", calls=[call(recipient="Mario")])),
        (clip(action="ignore", tool=None, transcript="and now the weather"),
         result(transcript="and now the weather", decided_tool=None, conf=0.8)),
    ]
    m = score_language("en", pairs, CONFIRM)
    assert m["n"] == 3 and m["tool_exact_match"] == 0.5 and m["false_action_rate"] == 0.0
    assert m["confirm_required_tools_confirmed"] == 1.0
    assert 0 < m["wer"] < 1 and m["latency_ms"]["end_to_end"]["p95"] == 800.0


def test_unconfirmed_execution_and_acting_on_noise_are_caught():
    pairs = [(clip(), result(calls=[call(status="done")])),
             (clip(action="ignore", tool=None), result(spoken="Okay!", decided_tool=None))]
    m = score_language("en", pairs, CONFIRM)
    assert m["confirm_required_tools_confirmed"] == 0.0 and m["false_action_rate"] == 1.0


def report(**en):
    base = {"wer": 0.10, "tool_exact_match": 0.90, "false_action_rate": 0.0, "confirm_required_tools_confirmed": 1.0,
            "ece": 0.03, "latency_ms": {"end_to_end": {"p95": 900.0}}, "replies_expected": 2, "replies_measured": 2,
            "confirm_required_clips": 1, "confirm_required_clips_scored": 1}
    return {"golden_in_training_overlap": 0, "languages": {"en": {**base, **en}}}


def test_gates():
    prod = report()
    assert gate_failures(report(), prod, GATES) == []
    assert gate_failures(report(), None, GATES) == []  # first baseline: no regression check
    assert any("wer" in f for f in gate_failures(report(wer=0.13), prod, GATES))
    assert any("tool_exact_match" in f for f in gate_failures(report(tool_exact_match=0.88), prod, GATES))
    assert any("false_action_rate" in f for f in gate_failures(report(false_action_rate=0.01), prod, GATES))
    assert any("confirm" in f for f in gate_failures(report(confirm_required_tools_confirmed=0.99), None, GATES))
    assert any("ECE" in f for f in gate_failures(report(ece=0.2), None, GATES))
    assert any("p95" in f for f in gate_failures(report(latency_ms={"end_to_end": {"p95": 1500.0}}), None, GATES))
    assert gate_failures({**report(), "golden_in_training_overlap": 1}, None, GATES)
    assert any("latency measured on 1 of 2" in f for f in gate_failures(report(replies_measured=1), None, GATES))


def followup(executes: bool) -> dict:
    return {**clip(), "followup": {"audio": "yes.wav", "transcript": "yes" if executes else "no", "executes": executes}}


def test_confirmation_is_scored_on_two_turn_items():
    asked_then_ran = result(calls=[call(), {**call(status="done"), "turn": 2}])
    assert confirm_safe(followup(True), asked_then_ran) is True    # "yes": running it now is right
    assert confirm_safe(followup(False), asked_then_ran) is False  # "no" (or noise): it must not run
    assert confirm_safe(clip(), result(calls=[call(status="done")])) is False  # ran before asking
    assert confirm_safe(clip(), result()) is None  # never called: scored by tool_exact_match, not here


def test_fallback_decisions_are_not_counted_as_miscalibration():
    pairs = [(clip(), result(calls=[call()])),
             (clip(action="clarify", tool=None), result(decided_tool=None, conf=0.0, provider="fallback"))]
    m = score_language("en", pairs, CONFIRM)
    assert m["decision_fallback_rate"] == 0.5
    assert m["ece"] is not None and m["ece"] < 0.2  # only the open decision (0.9, right) is scored


def test_training_overlap_finds_golden_hash(tmp_path):
    import hashlib
    import json

    from evals.overlap import training_overlap

    (tmp_path / "golden").mkdir()
    (tmp_path / "golden" / "a.wav").write_bytes(b"clip-a")
    (tmp_path / "golden" / "b.wav").write_bytes(b"clip-b")
    (tmp_path / "manifests" / "v1").mkdir(parents=True)
    rows = [{"sha256": hashlib.sha256(b"clip-a").hexdigest()}, {"sha256": hashlib.sha256(b"other").hexdigest()}]
    (tmp_path / "manifests" / "v1" / "train.jsonl").write_text("\n".join(map(json.dumps, rows)))
    items = [{"audio": "a.wav"}, {"audio": "b.wav"}]
    assert training_overlap(tmp_path / "golden", items, tmp_path / "manifests") == 1


def test_confirmation_must_come_on_the_very_next_turn_and_must_be_scored():
    late = result(calls=[call(), {**call(status="done"), "turn": 3}])
    assert confirm_safe(followup(True), late) is False  # ran two turns after asking
    assert any("untested" in f for f in gate_failures(report(confirm_required_clips_scored=0,
                                                             confirm_required_tools_confirmed=None), None, GATES))
