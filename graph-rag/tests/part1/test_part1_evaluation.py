"""Check evaluation accounting and dataset structure, not classifier perfection."""
from collections import Counter
import json
import runpy

import pytest

from acl_ms3.config import ROOT
from acl_ms3.pipeline import PipelineResult
from acl_ms3.retrieval.templates import TEMPLATES
from acl_ms3.understanding.intents import LABELS


@pytest.fixture(scope="module")
def evaluation():
    import sys

    scripts = str(ROOT / "scripts")
    sys.path.insert(0, scripts)
    try:
        return runpy.run_path(str(ROOT / "scripts/evaluate_part1.py"))
    finally:
        sys.path.remove(scripts)


def test_wrong_labels_and_abstentions_both_reduce_accuracy(evaluation):
    rows = [{"expected_intent": expected, "rules": {"intent": actual}} for expected, actual in [
        ('driver_performance', 'driver_performance'), ('driver_performance', 'constructor_performance'),
        ('driver_performance', None), ('constructor_performance', 'constructor_performance')]]
    result = evaluation["metrics"](rows, "rules")
    assert result["accuracy"] == 0.5
    assert result["wrong_label"] == result["clarifications"] == 1
    assert result["per_intent"]['driver_performance']["recall"] == 1 / 3
    assert result["per_intent"]['constructor_performance']["precision"] == 0.5


def test_absent_parameter_is_not_the_same_as_explicit_null(evaluation):
    result = PipelineResult("Example", status="answer", params={})
    assert not evaluation["check_turn"](result, {"params": {"circuit_id": None}})["passed"]
    result.params = {"circuit_id": None}
    assert evaluation["check_turn"](result, {"params": {"circuit_id": None}})["passed"]


def test_question_set_covers_all_labels_and_distinct_question_types():
    cases = json.loads((ROOT / "eval/part1_questions.json").read_text())["cases"]
    counts = Counter(c["expected_intent"] for c in cases)
    assert set(counts) == set(LABELS) and min(counts.values()) >= 4
    assert len({c["id"] for c in cases}) == len(cases)
    assert len({c["question"] for c in cases}) == len(cases)
    for label in LABELS:
        assert len({c["question_type"] for c in cases if c["expected_intent"] == label}) >= 4
    for case in cases:
        if case["expected_template"]:
            assert TEMPLATES[case["expected_template"]].intent == case["expected_intent"]
