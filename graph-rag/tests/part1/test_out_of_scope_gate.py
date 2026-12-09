"""General-knowledge and other-sport questions must be refused, even when they name a country.

Cases come from eval/retrieval_probes.json, written after the 9 December review found that
"What is the capital of France?" returned a list of French circuits. This is a regression set,
not an unseen benchmark. Both classifiers share the gate, so both are checked; the embedding
classifier is built without a model (the gate fires before any similarity is computed).
"""
import json

import pytest

from acl_ms3.config import ROOT
from acl_ms3.understanding import embeddings, rules
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer

PROBES = json.loads((ROOT / "eval" / "retrieval_probes.json").read_text(encoding="utf-8"))
# These probes name a Formula 1 entity but are not answerable; they are refused by other cues.
REFUSED_BY_GATE = [p for p in PROBES["out_of_scope"] if "no_data" not in p.get("allowed_statuses", [])]


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


@pytest.mark.parametrize("probe", REFUSED_BY_GATE, ids=lambda p: p["id"])
def test_rules_refuse_out_of_scope_probe(probe, gaz):
    decision = rules.classify(extract(probe["text"], gaz))
    assert decision.intent == "out_of_scope", (probe["text"], decision)


@pytest.mark.parametrize("probe", REFUSED_BY_GATE, ids=lambda p: p["id"])
def test_embedding_classifier_refuses_out_of_scope_probe(probe, gaz):
    classifier = embeddings.EmbeddingClassifier.__new__(embeddings.EmbeddingClassifier)
    decision = classifier.classify(extract(probe["text"], gaz))
    assert decision.intent == "out_of_scope", (probe["text"], decision)


@pytest.mark.parametrize("question", [
    "Which circuits are in France?",
    "Which drivers are British?",
    "Which constructors are Italian?",
    "How many Grands Prix were held in Japan?",
    "Which teams are British?",
    "What nationality is Ferrari?",
    "Which Brazilian drivers won a race?",
])
def test_formula_1_questions_that_name_a_country_are_not_refused(question, gaz):
    decision = rules.classify(extract(question, gaz))
    assert decision.intent not in (None, "out_of_scope"), (question, decision)


def test_a_country_alone_is_not_formula_1_evidence(gaz):
    from acl_ms3.understanding.intents import outside_f1

    assert outside_f1(extract("What is the capital of France?", gaz))
    assert outside_f1(extract("What do British people eat?", gaz))
    assert not outside_f1(extract("Which circuits are in France?", gaz))
    assert not outside_f1(extract("Who won the 2019 German Grand Prix?", gaz))
