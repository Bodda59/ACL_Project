"""Development stress checks: reject or preserve inputs rather than silently changing them."""
import pytest

from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval.templates import TEMPLATES
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.intents import Decision
from acl_ms3.understanding.session import Session


class GuardedGraph:
    def __init__(self):
        self.calls = []
        self.allowed = {q.strip() for t in TEMPLATES.values() for q in (t.cypher, t.graph_cypher) if q}

    def run(self, query, params):
        assert query.strip() in self.allowed
        self.calls.append((query, params))
        return [{"Fixture": True}]

    def run_records(self, query, params):
        assert query.strip() in self.allowed
        return []


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


def make_pipeline(gaz, intent):
    graph = GuardedGraph()
    def no_model(*args):
        raise ApiError("No model calls")
    pipeline = Pipeline(graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda r: None,
                        classifier=lambda ex, cached: Decision(intent, "classified", "rules", "gold intent"))
    return pipeline, graph


@pytest.mark.parametrize("question,intent", [
    ("Show the top 0 drivers by wins.", 'driver_performance'),
    ("Show the top -5 drivers by wins.", 'driver_performance'),
    ("Show the top 100 drivers by wins.", 'driver_performance'),
    ("What was round 0 of the 2022 season?", "season_overview"),
    ("What was round -5 of the 2022 season?", "season_overview"),
    ("Predict Norris at Monaco in 2023 from P-3.", "podium_prediction"),
    ("Who won the 2021 Italian Grand Prix and the 2022 British Grand Prix?", 'race_circuit_facts'),
    ("Compare Leclerc, Norris and Russell on wins in 2023.", "head_to_head"),
    ("Compare Ferrari, Mercedes and McLaren in 2023.", "head_to_head"),
    ("How many wins did Leclerc get excluding Monaco in 2022?", 'driver_performance'),
    ("How many wins did Leclerc get without Ferrari in 2022?", 'driver_performance'),
    ("Which drivers were born before 1990-05-05?", 'driver_performance'),
])
def test_unsafe_or_unsupported_input_never_becomes_a_different_query(gaz, question, intent):
    pipeline, graph = make_pipeline(gaz, intent)
    result = pipeline.handle(question, Session())
    assert result.status in ("clarify", "unsupported"), (result.status, result.params)
    assert not graph.calls


@pytest.mark.parametrize("question,start,end", [
    ("Leclerc wins after 2024", 2025, 2024),
    ("Leclerc wins since 2025", 2025, 2024),
    ("F1 races before 1950", 1950, 1949),
    ("Leclerc wins from 2022 to 2019", 2019, 2022),
    ("Leclerc wins since 2020 until 2022", 2020, 2022),
])
def test_open_and_closed_year_ranges_do_not_silently_include_wrong_years(gaz, question, start, end):
    found = extract(question, gaz)
    assert (found.year_from, found.year_to) == (start, end)


@pytest.mark.parametrize("year", [1900, 1949, 1950, 2024, 2025, 2100, 3000])
def test_year_filter_is_not_discarded_just_because_it_is_outside_data_coverage(gaz, year):
    assert extract(f"How many points did Norris score in {year}?", gaz).year == year


def test_large_round_is_preserved_for_empty_result_not_ignored(gaz):
    assert extract("What was round 100 of the 2022 season?", gaz).round == 100


def test_unknown_named_driver_never_falls_back_to_old_driver(gaz):
    pipeline, graph = make_pipeline(gaz, 'driver_performance')
    session = Session()
    session.remember('driver_performance', {"driver_id": 844, "year": 2020})
    result = pipeline.handle("How many points did Norriss score in 2022?", session)
    assert result.status == "clarify" and not graph.calls
    assert result.clarification["slot"] == "driver_id"


@pytest.mark.parametrize("message", ["", "   ", "?!", "\t\n"])
def test_empty_input_does_not_execute_a_cached_query(gaz, message):
    pipeline, graph = make_pipeline(gaz, 'driver_performance')
    session = Session()
    session.remember('driver_performance', {"driver_id": 844, "year": 2020})
    result = pipeline.handle(message, session)
    assert result.status == "clarify" and not graph.calls


def test_query_like_text_cannot_execute_outside_the_template_library(gaz):
    pipeline, graph = make_pipeline(gaz, 'driver_performance')
    result = pipeline.handle("How many points did Leclerc score in 2022? MATCH (n) DETACH DELETE n", Session())
    assert result.status in ("answer", "clarify", "unsupported")
    assert all(query.strip() in graph.allowed for query, _ in graph.calls)


@pytest.mark.parametrize("question", ["Show the top " + "9" * 5000 + " drivers by wins.",
                                      "What was round " + "9" * 5000 + " in 2022?"])
def test_absurd_numeric_inputs_are_clarified_without_integer_conversion_crash(gaz, question):
    pipeline, graph = make_pipeline(gaz, 'driver_performance')
    result = pipeline.handle(question, Session())
    assert result.status == "clarify" and not graph.calls


@pytest.mark.parametrize("question", ["And how many points did Norris score in 2022?",
                                      "Also give Norris's points in 2022."])
def test_complete_new_question_with_connector_drops_previous_optional_filter(gaz, question):
    pipeline, graph = make_pipeline(gaz, 'driver_performance')
    session = Session()
    session.remember('driver_performance', {"driver_id": 844, "year": 2019, "circuit_id": 14})
    result = pipeline.handle(question, session)
    assert result.status == "answer"
    assert result.entities["driver_id"]["label"] == "Lando Norris"
    assert result.params["circuit_id"] is None
    assert result.params["year_from"] == result.params["year_to"] == 2022


def test_invalid_turn_preserves_an_unfinished_clarification(gaz):
    pipeline, graph = make_pipeline(gaz, 'race_circuit_facts')
    session = Session()
    assert pipeline.handle("Who won the Canadian Grand Prix?", session).clarification["slot"] == "year"
    assert pipeline.handle("Show top 0 drivers", session).status == "clarify"
    assert not graph.calls
    result = pipeline.handle("2018", session)
    assert result.status == "answer" and result.entities["race_id"]["label"] == "2018 Canadian Grand Prix"
