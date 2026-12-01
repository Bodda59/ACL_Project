"""Dataset-wide candidate preservation and deterministic development wording sweep."""
import runpy

import pytest

from acl_ms3.config import ROOT
from acl_ms3.understanding import rules
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


@pytest.mark.parametrize("kind", ["driver", "constructor", "circuit"])
@pytest.mark.parametrize("style", ["original", "lowercase", "uppercase"])
def test_every_full_entity_name_preserves_its_candidate(gaz, kind, style):
    items = {"driver": gaz.drivers, "constructor": gaz.constructors, "circuit": gaz.circuits}[kind]
    missing = []
    for entity_id in items:
        name = gaz.label(kind, entity_id)
        question = f"Tell me about {name}."
        if style == "lowercase":
            question = question.lower()
        elif style == "uppercase":
            question = question.upper()
        extraction = extract(question, gaz)
        found = [value for m in extraction.mentions
                 for candidate_kind, value in (m.candidates if m.kind == "driver_or_team"
                     else [(m.kind, v) for v in m.candidates]) if candidate_kind == kind]
        if entity_id not in found:
            missing.append((entity_id, name))
    assert not missing, missing


def test_rule_wording_sweep_has_no_known_family_mismatches(gaz):
    cases = runpy.run_path(str(ROOT / "scripts/stress_part1.py"))["cases"]()
    failures = []
    for case in cases:
        actual = rules.classify(extract(case["question"], gaz)).intent
        if actual != case["expected_intent"]:
            failures.append((case["id"], case["expected_intent"], actual))
    assert not failures, failures
