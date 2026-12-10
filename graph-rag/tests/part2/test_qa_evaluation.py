"""Validate QA gold specification and prevent misleading passes in its scorer."""
import json
import runpy

import pytest

from acl_ms3.config import ROOT
from acl_ms3.pipeline import PipelineResult
from acl_ms3.retrieval.templates import PRE_RACE_TEMPLATES, TEMPLATES
from acl_ms3.understanding.gazetteer import Gazetteer


@pytest.fixture(scope="module")
def qa():
    return runpy.run_path(str(ROOT / "scripts/evaluate_qa.py"))


def test_gold_refs_resolve_without_pipeline_and_missing_refs_fail(qa):
    gaz = Gazetteer.load()
    assert qa["resolve_slots"]({"driver_id":"driver:hamilton", "constructor_id":"constructor:ferrari",
                                "circuit_id":"circuit:monza", "year_from":2022}, gaz) == {
                                "driver_id":1,"constructor_id":6,"circuit_id":14,"year_from":2022}
    with pytest.raises(ValueError):
        qa["resolve_slots"]({"driver_id":"driver:nonexistent-driver"}, gaz)


def test_matching_rows_cannot_hide_wrong_driver_filter(qa):
    expected = {"intent":'driver_performance',"status":"answer","template":"T_driver_stats"}
    gold = {"params":{"driver_id":1},"rows":[{"Points":10}],"cypher":"RETURN example"}
    actual = PipelineResult("Example",intent='driver_performance',status="answer",template_id="T_driver_stats",
                            params={"driver_id":1},rows=[{"Points":10}],cypher="RETURN example")
    assert qa["judge"](actual,expected,gold,[(gold["cypher"],gold["params"])],0)["passed"]
    actual.params = {"driver_id":2}
    checked = qa["judge"](actual,expected,gold,[(actual.cypher,actual.params)],0)
    assert not checked["passed"] and "entities/filters" in checked["failures"]


def test_empty_result_is_not_interchangeable_with_zero_points(qa):
    expected = {"intent":'driver_performance',"status":"no_data","template":"T_driver_stats"}
    gold = {"params":{"driver_id":1},"rows":[],"cypher":"RETURN example"}
    actual = PipelineResult("Example",intent='driver_performance',status="no_data",template_id="T_driver_stats",
                            params={"driver_id":1},rows=[{"Points":0}],cypher="RETURN example")
    checked = qa["judge"](actual,expected,gold,[(actual.cypher,actual.params)],0)
    assert not checked["passed"] and "retrieved facts/order" in checked["failures"]


@pytest.mark.parametrize(("filename", "follow_up"), [
    ("qa_questions.json", "follow_up_year"),
    ("qa_final_questions.json", "follow_up"),
])
def test_qa_spec_has_required_coverage_and_explicit_gold_slots(qa, filename, follow_up):
    cases = json.loads((ROOT / "eval" / filename).read_text(encoding="utf-8"))["cases"]
    gaz = Gazetteer.load()
    assert len(cases) >= 30 and len({c["id"] for c in cases}) == len(cases)
    assert {"ambiguous_name",follow_up,"out_of_scope","empty_results"} <= {c["category"] for c in cases}
    expected_families = {t.intent for t in TEMPLATES.values() if t not in PRE_RACE_TEMPLATES}
    covered = set()
    for case in cases:
        for turn in case["turns"]:
            e = turn["expected"]
            if e.get("template"):
                t = TEMPLATES[e["template"]]
                assert t.intent == e["intent"]
                t.params(qa["resolve_slots"](e["slots"],gaz))
                covered.add(e["intent"])
    assert covered == expected_families
