"""Development regressions and embedding decision checks, not final evaluation.

Embedding decision tests inject vectors/scores, so the test suite never downloads
a model. The separate development review script runs the actual pretrained model.
"""
import json

import numpy as np
import pytest

from acl_ms3.understanding import embeddings, rules
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.config import DATA
from acl_ms3.understanding.intents import LABELS


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


def test_embedding_examples_and_query_templates_use_shared_labels():
    from acl_ms3.retrieval.templates import TEMPLATES

    examples = json.loads((DATA / "intent_examples.json").read_text())["examples"]
    assert set(examples) == set(LABELS)
    assert all(examples.values())
    assert {t.intent for t in TEMPLATES.values()} == set(LABELS) - {"out_of_scope"}


@pytest.mark.parametrize("question,expected", [
    ("How were Ferrari's points split between its drivers in 2020?", 'constructor_performance'),
    ("Which drivers raced for Ferrari in 2020?", 'constructor_performance'),
    ("Compare Alonso and Vettel on qualifying positions in 2013.", "head_to_head"),
    ("What was Alonso's qualifying position at Monaco in 2013?", "qualifying_grid"),
    ("How many stops did each driver make at the 2023 Qatar Grand Prix?", "pit_stops"),
    ("How many places did Norris gain at the 2021 Italian Grand Prix?", "qualifying_grid"),
    ("List the races in order for the 2022 season.", "season_overview"),
    ("Who won every race in 2022?", "season_overview"),
    ("Which drivers were born in 1985?", 'driver_performance'),
    ("Which drivers competed in 1985?", "season_overview"),
    ("Predict the football match score.", "out_of_scope"),
    ("Forecast tomorrow's stock price.", "out_of_scope"),
])
def test_rule_boundaries(gaz, question, expected):
    assert rules.classify(extract(question,gaz)).intent == expected


def test_shared_driver_team_name_is_not_masked_as_a_team_in_driver_comparison(gaz):
    extraction=extract("Compare Ayrton Senna and Prost on career wins.",gaz)
    assert extraction.masked.count("<driver>") == 2
    assert extraction.of("driver_or_team")  # candidates remain available, not silently resolved
    assert rules.classify(extraction).intent == "head_to_head"


@pytest.fixture
def neural(monkeypatch):
    monkeypatch.setattr(embeddings,"MIN_SCORE",0.77)
    monkeypatch.setattr(embeddings,"MIN_MARGIN",0.015)
    return embeddings.EmbeddingClassifier(encode=lambda texts:np.tile([1.,0.],(len(texts),1)))


@pytest.mark.parametrize("ranked,expected", [
    ([('driver_performance',0.90),('constructor_performance',0.80)],'driver_performance'),
    ([('driver_performance',0.76),('constructor_performance',0.60)],None),
    ([('driver_performance',0.90),('constructor_performance',0.899)],None),
    ([("out_of_scope",0.95),('driver_performance',0.80)],None),
])
def test_embedding_score_and_margin_gates(gaz,neural,ranked,expected):
    neural.scores=lambda text:ranked
    decision=neural.classify(extract("How many wins did Leclerc get in 2022?",gaz))
    assert decision.intent == expected




def test_embedding_preserves_elliptical_follow_up_without_scoring(gaz,neural):
    def unexpected_score(text):
        raise AssertionError("A year-only follow-up must use session context, not similarity.")
    neural.scores=unexpected_score
    result=neural.classify(extract("And in 2020?",gaz),'driver_performance')
    assert result.intent == 'driver_performance' and result.status == "follow_up"


@pytest.mark.parametrize("question,expected", [
    ("Which engine failures caused Ferrari retirements in 2023?", 'recorded_issues'),
    ("Which engine supplier does Ferrari use?", "out_of_scope"),
    ("Which engine does Ferrari use?", "out_of_scope"),
])
def test_engine_failure_is_not_confused_with_engine_supplier(gaz, neural, question, expected):
    neural.scores = lambda text: [('recorded_issues', 0.95), ('constructor_performance', 0.70)]
    extraction = extract(question, gaz)
    assert rules.classify(extraction).intent == expected
    assert neural.classify(extraction).intent == expected


@pytest.mark.parametrize('question', [
    'Give the total number of driver records stored in the database.',
    'How many qualifying records does this dataset contain?',
    'What is the earliest year with qualifying data in this database?',
    'Show status descriptions containing the word accident.',
    'Which seasons does the database cover?',
    'From which year is pit stop data available?',
    'List statuses mentioning gearbox.',
])
def test_retired_metadata_is_refused_by_both_classifiers_before_similarity(gaz,neural,question):
    def forbidden_score(text):
        raise AssertionError('Removed capabilities must not be guessed by similarity.')
    neural.scores=forbidden_score
    extraction=extract(question,gaz)
    assert rules.classify(extraction,'driver_performance').intent=='out_of_scope'
    assert neural.classify(extraction,'driver_performance').intent=='out_of_scope'


@pytest.mark.parametrize('question,intent', [
    ('How many wins did Leclerc get in this dataset in 2022?','driver_performance'),
    ('Who won the Canadian Grand Prix in 2018 in this dataset?','race_circuit_facts'),
    ('Give Sainz retirement reasons and status descriptions in 2022.','recorded_issues'),
])
def test_named_f1_facts_are_not_confused_with_standalone_metadata(gaz,question,intent):
    assert rules.classify(extract(question,gaz)).intent==intent
