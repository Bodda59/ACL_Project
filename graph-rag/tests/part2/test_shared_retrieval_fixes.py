"""Development regressions for extraction/router defects found in the frozen baseline.

Supplying the gold intent isolates these stages from classifier mistakes. These
questions are now seen development regressions, not additional unseen accuracy.
"""
import pytest

from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval import router
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.intents import Decision
from acl_ms3.understanding.session import Session


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


@pytest.mark.parametrize("question", [
    "Give the drivers who retired at the 2021 Azerbaijan Grand Prix and their recorded reasons.",
    "Rank the top five drivers by their total F1 wins.",
])
def test_possessive_refers_to_plural_subject_in_current_question(gaz, question):
    assert extract(question, gaz).pronoun is None


@pytest.mark.parametrize("question", ["How many points did they score in 2022?",
                                      "What about their wins in 2021?",
                                      "Show their teams and their points."])
def test_real_plural_followups_still_need_context(gaz, question):
    assert extract(question, gaz).pronoun == "plural"




@pytest.mark.parametrize("intent,question,slots,template", [
    ('constructor_performance', "How did Ferrari's two drivers contribute to its points total in 2022?",
     {"constructor_id": 6, "year": 2022}, "T_constructor_points_split"),
    ('race_circuit_facts', "Give the date and round number of the 2018 Belgian Grand Prix.",
     {"gp_name": "Belgian Grand Prix", "year": 2018}, "T_race_details"),
    ("qualifying_grid", "Give Carlos Sainz's Q1, Q2 and Q3 times from the 2023 Singapore Grand Prix.",
     {"driver_id": 832, "gp_name": "Singapore Grand Prix", "year": 2023}, "T_driver_qualifying_race"),
    ("qualifying_grid", "Give the Q1, Q2 and Q3 times from the 2023 Singapore Grand Prix.",
     {"gp_name": "Singapore Grand Prix", "year": 2023}, "T_race_qualifying"),
    ("qualifying_grid", "How many times did Esteban Ocon reach Q3 in 2022?",
     {"driver_id": 839, "year": 2022}, "T_driver_q3"),
    ("season_overview", "Show the drivers whose primary team changed between 2018 and 2019.",
     {"year_from": 2018, "year_to": 2019}, "T_team_changes"),
])
def test_question_meaning_selects_matching_template(gaz, intent, question, slots, template):
    chosen, _, _ = router.route(intent, extract(question, gaz).masked, slots)
    assert chosen is not None and chosen.id == template


class RecordingGraph:
    def __init__(self):
        self.calls = []

    def run(self, cypher, params):
        self.calls.append(params)
        return [{"Value": 1}]

    def run_records(self, *args):
        return []


def no_model(*args):
    raise ApiError("No model calls in these checks")


def test_generic_driver_list_drops_cached_team_and_keeps_top_five(gaz):
    graph = RecordingGraph()
    pipeline = Pipeline(graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda r: None,
                        classifier=lambda ex, cached: Decision(
                            'driver_performance', "classified", "rules", "gold intent for isolation"))
    session = Session()
    session.remember('constructor_performance', {"constructor_id": 6, "year": 2022})
    result = pipeline.handle("Rank the top five drivers by their total F1 wins.", session)
    assert result.status == "answer" and result.template_id == "T_rank_drivers"
    assert result.params["limit"] == 5  # spoken 'five' already works; do not rewrite it
    assert result.params["year_from"] is None and result.params["year_to"] is None
    assert "constructor_id" not in result.entities and "driver_id" not in result.entities


def test_real_their_followup_still_resolves_previous_team(gaz):
    graph = RecordingGraph()
    pipeline = Pipeline(graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda r: None)
    session = Session()
    pipeline.handle("How many points did Ferrari score in 2022?", session)
    result = pipeline.handle("How many wins did they get in 2021?", session)
    assert result.status == "answer" and result.intent == 'constructor_performance'
    assert result.entities["constructor_id"]["label"] == "Ferrari"
    assert result.params["year_from"] == result.params["year_to"] == 2021
