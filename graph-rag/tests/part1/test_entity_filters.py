"""Regression checks: requested filters must survive extraction and reach query results.

These are development correctness checks, not held-out classifier evaluation.
No test calls a language model or writes to the database.
"""
import os

import pytest

from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.session import Session


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


@pytest.mark.parametrize("question,field,expected", [
    ("What was round 5 of the 2021 season?", "round", 5),
    ("Who scored the most Grand Prix points after round 10 of 2021?", "round", 10),
])
def test_extract_requested_filter(gaz, question, field, expected):
    assert getattr(extract(question, gaz), field) == expected


def test_unrequested_filters_remain_absent(gaz):
    result = extract("List the 2021 races in order.", gaz)
    assert result.round is None


def no_model(model, messages):
    raise ApiError("No model calls in regression tests")


@pytest.fixture(scope="module")
def pipeline(gaz):
    if not os.getenv("NEO4J_URI"):
        pytest.skip("no Neo4j settings")
    from acl_ms3.retrieval.neo4j_client import GraphClient

    graph = GraphClient()
    yield Pipeline(graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda record: None)
    graph.close()


def test_round_filter_reaches_query_and_returned_races(pipeline):
    result = pipeline.handle("What was round 5 of the 2021 season?", Session())
    assert result.status == "answer", result.reply
    assert result.template_id == "T_season_calendar"
    assert result.params["round"] == 5
    assert len(result.rows) == 1
    assert result.rows[0]["Round"] == 5


