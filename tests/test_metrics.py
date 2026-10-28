import unicodedata

import pytest

from evals.metrics.calibration import expected_calibration_error
from evals.metrics.latency import percentile, summarize
from evals.metrics.tool_match import argument_accuracy, exact_match
from evals.metrics.wer import error_rate, normalize


def test_normalizer_folds_case_punctuation_and_unicode_forms():
    assert normalize("Hello, WORLD!  ") == "hello world"
    nfd = unicodedata.normalize("NFD", "café")
    assert normalize(nfd) == normalize("café")


def test_wer():
    assert error_rate(["send a text to maria"], ["Send a text to Maria."], "en-US") == 0
    assert error_rate(["send a text to maria"], ["send text to mario"], "en-US") == pytest.approx(2 / 5)
    assert error_rate(["a b", "c d"], ["a b", "c x"], "en") == pytest.approx(1 / 4)


def test_hindi_is_scored_by_characters_after_nfc():
    ref = "नमस्ते"
    assert error_rate([ref], [unicodedata.normalize("NFD", ref)], "hi-IN") == 0
    assert 0 < error_rate([ref], ["नमस्त"], "hi") < 1


def test_tool_match():
    ref = {"recipient": "Maria", "body": "Running late.", "channel": "sms"}
    assert exact_match("send_message", ref, "send_message", {**ref, "body": "running late"})
    assert not exact_match("send_message", ref, "send_message", {**ref, "extra": 1})
    assert not exact_match("send_message", ref, "set_timer", ref)
    assert argument_accuracy(ref, {**ref, "recipient": "Mario"}) == pytest.approx(2 / 3)


def test_ece():
    assert expected_calibration_error([1.0, 1.0], [True, True]) == 0
    assert expected_calibration_error([0.9] * 10, [True] * 5 + [False] * 5) == pytest.approx(0.4)


def test_percentiles_are_measured_values():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50 and percentile(values, 95) == 95
    assert summarize({"asr": [10.0, 30.0, 20.0]})["asr"] == {"p50": 20.0, "p95": 30.0, "n": 3}
