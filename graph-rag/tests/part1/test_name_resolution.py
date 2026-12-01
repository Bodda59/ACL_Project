"""Development checks for names and clarification, independent of classifier accuracy.

The requested intent is supplied where necessary to isolate entity handling.
The graph is recorded, not queried; no LLM or database connection is used.
"""
import os

import pytest

from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.intents import Decision
from acl_ms3.understanding.session import Session


class RecordingGraph:
    def __init__(self):
        self.calls = []

    def run(self, cypher, params):
        self.calls.append((cypher, params))
        return [{"Value": 1}]

    def run_records(self, cypher, params):
        return []


def no_model(*args):
    raise ApiError("No live model in entity checks")


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


@pytest.fixture
def setup(gaz):
    def make(intent):
        graph = RecordingGraph()
        pipeline = Pipeline(
            graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda record: None,
            classifier=lambda ex, cached: Decision(intent, "classified", "rules", "entity check"))
        return pipeline, Session(), graph
    return make


@pytest.mark.parametrize("intent,question,slot,name", [
    ('driver_performance', "What is Lewis Hamilton's nationality?", "driver_id", "Lewis Hamilton"),
    ('driver_performance', "When was Kimi Räikkönen born?", "driver_id", "Kimi Räikkönen"),
    ('driver_performance', "What is kimi raikkonen's nationality?", "driver_id", "Kimi Räikkönen"),
    ('driver_performance', "What is Checo's nationality?", "driver_id", "Sergio Pérez"),
    ('driver_performance', "What is the nationality of HAM?", "driver_id", "Lewis Hamilton"),
    ('driver_performance', "How many podiums did Leclerc get in 2022?", "driver_id", "Charles Leclerc"),
    ('constructor_performance', "How many points did redbull score in 2023?", "constructor_id", "Red Bull"),
    ('constructor_performance', "How many points did mercedes amg score in 2020?", "constructor_id", "Mercedes"),
    ('race_circuit_facts', "Where is Spa?", "circuit_id", "Circuit de Spa-Francorchamps"),
    ('race_circuit_facts', "Where is Melbourne?", "circuit_id", "Albert Park Grand Prix Circuit"),
    ('race_circuit_facts', "Where is Baku?", "circuit_id", "Baku City Circuit"),
    ('race_circuit_facts', "Who won at Barcelona in 2023?", "race_id", "2023 Spanish Grand Prix"),
])
def test_recognized_names_and_aliases(setup, intent, question, slot, name):
    pipeline, session, graph = setup(intent)
    result = pipeline.handle(question, session)
    assert result.status == "answer", result.reply
    assert result.entities[slot]["label"] == name
    assert len(graph.calls) == 1


@pytest.mark.parametrize("intent,question,choice", [
    ('driver_performance', "How many wins does Schumacher have?", "Michael Schumacher"),
    ('constructor_performance', "What nationality is Lotus?", "Lotus F1"),
    ('race_circuit_facts', "Where is Barcelona?", "Circuit de Barcelona-Catalunya"),
    ('race_circuit_facts', "Who won at Spielberg in 2020?", "2020 Styrian Grand Prix"),
])
def test_ambiguity_asks_before_retrieval_and_accepts_choice(setup, intent, question, choice):
    pipeline, session, graph = setup(intent)
    result = pipeline.handle(question, session)
    assert result.status == "clarify"
    assert choice in {option["reply"] for option in result.clarification["options"]}
    assert graph.calls == []
    resolved = pipeline.handle(choice, session)
    assert resolved.status == "answer", resolved.reply
    assert choice in {value["label"] for value in resolved.entities.values()}
    assert len(graph.calls) == 1


def test_year_can_resolve_shared_surname(setup):
    pipeline, session, _ = setup('driver_performance')
    result = pipeline.handle("How many wins did Schumacher get in 2021?", session)
    assert result.entities["driver_id"]["label"] == "Mick Schumacher"


@pytest.mark.parametrize("intent,question,slot,reply,expected_slot,expected", [
    ('race_circuit_facts', "Who won the German Grand Prix?", "year", "2019", "year", "2019"),
    ('driver_performance', "How many podiums in 2022?", "driver_id", "Leclerc", "driver_id", "Charles Leclerc"),
    ('constructor_performance', "How many points did the team score in 2020?", "constructor_id", "Ferrari", "constructor_id", "Ferrari"),
    ('race_circuit_facts', "Where is the circuit?", "circuit_id", "Monza", "circuit_id", "Autodromo Nazionale di Monza"),
    ("head_to_head", "Compare Leclerc as a teammate.", "driver2_id", "Sainz", "driver2_id", "Carlos Sainz"),
    ("head_to_head", "Compare Ferrari with another constructor.", "constructor2_id", "Mercedes", "constructor2_id", "Mercedes"),
])
def test_missing_input_is_requested_and_typed_reply_completes_it(
        setup, intent, question, slot, reply, expected_slot, expected):
    pipeline, session, graph = setup(intent)
    result = pipeline.handle(question, session)
    assert result.status == "clarify"
    assert result.clarification["slot"] == slot
    assert graph.calls == []
    resolved = pipeline.handle(reply, session)
    assert resolved.status == "answer", resolved.reply
    assert resolved.entities[expected_slot]["label"] == expected


def test_ambiguous_typed_reply_preserves_original_comparison(setup):
    pipeline, session, graph = setup("head_to_head")
    pipeline.handle("Compare Leclerc as a teammate.", session)
    result = pipeline.handle("Schumacher", session)
    assert result.status == "clarify" and graph.calls == []
    resolved = pipeline.handle("Michael Schumacher", session)
    assert resolved.status == "answer", resolved.reply
    assert resolved.entities["driver_id"]["label"] == "Charles Leclerc"
    assert resolved.entities["driver2_id"]["label"] == "Michael Schumacher"


def test_every_configured_alias_points_to_existing_lookup_records(gaz):
    for section, table in (("drivers", gaz.drivers), ("constructors", gaz.constructors),
                           ("circuits", gaz.circuits)):
        references = {record["ref"] for record in table.values()}
        for alias, targets in gaz.aliases[section].items():
            assert targets and set(targets) <= references, (section, alias, targets)


@pytest.fixture(scope="module")
def live_pipeline(gaz):
    if not os.getenv("NEO4J_URI"):
        pytest.skip("no Neo4j settings")
    from acl_ms3.retrieval.neo4j_client import GraphClient

    graph = GraphClient()
    pipeline = Pipeline(
        graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda record: None,
        classifier=lambda ex, cached: Decision("head_to_head", "classified", "rules", "entity check"))
    yield pipeline
    graph.close()


@pytest.mark.parametrize("question,reply,first_column,first,second_column,second", [
    ("Compare Leclerc as a teammate.", "Sainz", "Driver_1", "Charles Leclerc", "Driver_2", "Carlos Sainz"),
    ("Compare Ferrari with another constructor.", "Mercedes", "Team_1", "Ferrari", "Team_2", "Mercedes"),
])
def test_completed_comparison_returns_intended_entities(
        live_pipeline, question, reply, first_column, first, second_column, second):
    session = Session()
    assert live_pipeline.handle(question, session).status == "clarify"
    result = live_pipeline.handle(reply, session)
    assert result.status == "answer", result.reply
    assert result.rows
    assert all(row[first_column] == first and row[second_column] == second for row in result.rows)
