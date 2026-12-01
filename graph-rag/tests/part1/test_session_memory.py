"""Session regression cases, with no database or model calls.

These are development checks of context transitions, not held-out classifier scores.
"""
import os

import pytest

from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.session import Session


class RecordingGraph:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.empty = False

    def run(self, cypher, params):
        self.calls.append((cypher, params))
        if self.fail:
            raise RuntimeError("Simulated database connection failure")
        return [] if self.empty else [{"Value": 1}]

    def run_records(self, cypher, params):
        return []


def no_model(*args):
    raise ApiError("No model calls in session checks")


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


@pytest.fixture
def conversation(gaz):
    graph = RecordingGraph()
    pipeline = Pipeline(graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda r: None)
    return pipeline, Session(), graph


@pytest.mark.parametrize("question", [
    "Compare Alonso and Vettel on qualifying positions in 2013.",
    "Who outqualified whom, Alonso or Vettel, in 2013?",
])
def test_qualifying_comparison_never_runs_a_starting_grid_query(conversation, question):
    pipeline, session, graph = conversation
    result = pipeline.handle(question, session)
    assert result.intent == "head_to_head" and result.status == "unsupported"
    assert "qualifying" in result.reply and "starting" in result.reply
    assert not graph.calls and result.cypher is None


def test_starting_grid_comparison_remains_supported(conversation):
    pipeline, session, graph = conversation
    result = pipeline.handle("Who started ahead more often, Alonso or Vettel, in 2013?", session)
    assert result.status == "answer" and result.template_id == "T_h2h_drivers_grid"
    assert result.params["year_from"] == result.params["year_to"] == 2013
    assert len(graph.calls) == 1


def test_prediction_handoff_is_distinct_from_historical_podium_lookup(conversation):
    pipeline, session, graph = conversation
    historical = pipeline.handle("Did Norris finish on the podium at the 2021 Italian Grand Prix?", session)
    assert historical.status == "answer" and historical.template_id == "T_race_driver_result"
    calls = len(graph.calls)
    prediction = pipeline.handle("Predict Norris at the 2024 Miami Grand Prix from P3.", session)
    assert prediction.status == "prediction" and prediction.cypher is None
    assert prediction.prediction["driver_id"] and prediction.prediction["race_id"]
    assert prediction.prediction["grid"] == 3 and len(graph.calls) == calls


def test_year_and_range_replace_each_other(conversation):
    pipeline, session, _ = conversation
    pipeline.handle("How many wins did Leclerc get between 2019 and 2021?", session)
    year = pipeline.handle("And in 2022?", session)
    assert year.params["year_from"] == year.params["year_to"] == 2022
    assert "year_from" not in session.context and "year_to" not in session.context
    span = pipeline.handle("And between 2020 and 2023?", session)
    assert (span.params["year_from"], span.params["year_to"]) == (2020, 2023)
    assert "year" not in session.context


def test_fresh_question_drops_previous_optional_filters(conversation):
    pipeline, session, _ = conversation
    pipeline.handle("How many wins did Leclerc get at Monza in 2019?", session)
    result = pipeline.handle("How many wins did Norris get?", session)
    assert result.entities["driver_id"]["label"] == "Lando Norris"
    assert all(result.params[k] is None for k in ("year_from", "year_to", "circuit_id", "constructor_id"))


def test_new_race_and_year_replace_previous_race(conversation):
    pipeline, session, _ = conversation
    pipeline.handle("Who won the 2021 Italian Grand Prix?", session)
    changed = pipeline.handle("What about the British Grand Prix?", session)
    assert changed.entities["race_id"]["label"] == "2021 British Grand Prix"
    changed = pipeline.handle("And in 2022?", session)
    assert changed.entities["race_id"]["label"] == "2022 British Grand Prix"


def test_explicit_topic_switch_does_not_carry_driver_or_circuit_filter(conversation):
    pipeline, session, _ = conversation
    pipeline.handle("How many wins did Leclerc get at Monza in 2019?", session)
    result = pipeline.handle("How many points did Ferrari score in 2022?", session)
    assert result.intent == 'constructor_performance'
    assert result.params["circuit_id"] is None
    assert result.params["year_from"] == result.params["year_to"] == 2022
    assert "driver_id" not in result.entities


def test_limit_survives_follow_up_but_not_a_fresh_question(conversation):
    pipeline, session, _ = conversation
    pipeline.handle("Show the top 5 at the 2021 Italian Grand Prix.", session)
    assert pipeline.handle("And in 2022?", session).params["limit"] == 5
    assert pipeline.handle("What about the top 3?", session).params["limit"] == 3
    assert pipeline.handle("Show the results of the 2019 German Grand Prix.", session).params["limit"] == 10


def test_explicit_fastest_replaces_longest_and_survives_a_year_change(conversation):
    pipeline, session, _ = conversation
    assert pipeline.handle("What was the longest pit stop at the 2021 Monaco Grand Prix?", session).params["slowest"]
    fastest = pipeline.handle("What about the fastest?", session)
    assert fastest.params["slowest"] is False
    assert pipeline.handle("And in 2019?", session).params["slowest"] is False
    assert pipeline.handle("What about the longest?", session).params["slowest"] is True


def test_participant_kind_can_change_without_old_wording_winning(conversation):
    pipeline, session, _ = conversation
    assert pipeline.handle("Which teams competed in 2010?", session).params["kind"] == "team"
    assert pipeline.handle("What about drivers?", session).params["kind"] == "driver"
    assert pipeline.handle("And in 2012?", session).params["kind"] == "driver"




@pytest.mark.parametrize("off_topic", ["What is the weather in Cairo?", "What is the weather in Monaco?",
                                        "Show data coverage in 2022."])
def test_off_topic_turn_preserves_pending_clarification(conversation, off_topic):
    pipeline, session, graph = conversation
    assert pipeline.handle("Who won the German Grand Prix?", session).status == "clarify"
    result = pipeline.handle(off_topic, session)
    assert result.status == "out_of_scope" and not graph.calls
    resolved = pipeline.handle("2019", session)
    assert resolved.status == "answer", resolved.reply
    assert resolved.entities["race_id"]["label"] == "2019 German Grand Prix"


def test_new_question_cancels_pending_question(conversation):
    pipeline, session, _ = conversation
    pipeline.handle("Who won the German Grand Prix?", session)
    pipeline.handle("How many podiums did Leclerc get in 2022?", session)
    result = pipeline.handle("2019", session)
    assert result.intent == 'driver_performance' and result.template_id == "T_driver_stats"
    assert result.entities["driver_id"]["label"] == "Charles Leclerc"
    assert result.params["year_from"] == result.params["year_to"] == 2019


def test_wrong_entity_type_does_not_change_pending_question(conversation):
    pipeline, session, graph = conversation
    pipeline.handle("Who won the German Grand Prix?", session)
    wrong = pipeline.handle("Leclerc", session)
    assert wrong.status == "clarify" and not graph.calls
    result = pipeline.handle("2019", session)
    assert result.status == "answer" and result.template_id == "T_race_classification"
    assert "driver_id" not in result.params


def test_typed_metric_completes_ranking_clarification(conversation):
    pipeline, session, _ = conversation
    result = pipeline.handle("Show the all-time leaderboard.", session)
    assert result.status == "clarify" and result.clarification["slot"] == "metric"
    result = pipeline.handle("wins", session)
    assert result.status == "answer" and result.params["metric"] == "wins"


def test_database_failure_requires_full_question_before_short_follow_up(conversation):
    pipeline, session, graph = conversation
    pipeline.handle("Who won the 2019 German Grand Prix?", session)
    graph.fail = True
    assert pipeline.handle("How many podiums did Leclerc get in 2022?", session).status == "error"
    calls = len(graph.calls)
    graph.fail = False
    follow_up = pipeline.handle("And in 2020?", session)
    assert follow_up.status == "clarify" and len(graph.calls) == calls
    assert "full question" in follow_up.reply
    assert pipeline.handle("How many podiums did Leclerc get in 2020?", session).status == "answer"


def test_empty_result_keeps_valid_request_context(conversation):
    pipeline, session, graph = conversation
    graph.empty = True
    assert pipeline.handle("How many podiums did Leclerc get in 2022?", session).status == "no_data"
    graph.empty = False
    result = pipeline.handle("And in 2020?", session)
    assert result.status == "answer" and result.params["year_from"] == 2020


def test_users_do_not_share_context(conversation):
    pipeline, first_user, graph = conversation
    pipeline.handle("How many podiums did Leclerc get in 2022?", first_user)
    calls = len(graph.calls)
    second_user = Session()
    result = pipeline.handle("And in 2020?", second_user)
    assert result.status == "clarify" and len(graph.calls) == calls
    assert not second_user.last and first_user.last["driver_id"] == 844


@pytest.fixture(scope="module")
def live_pipeline(gaz):
    if not os.getenv("NEO4J_URI"):
        pytest.skip("no Neo4j settings")
    from acl_ms3.retrieval.neo4j_client import GraphClient

    graph = GraphClient()
    yield Pipeline(graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda record: None)
    graph.close()


def test_live_follow_up_preserves_requested_top_five(live_pipeline):
    session = Session()
    assert live_pipeline.handle("Show the top 5 at the 2021 Italian Grand Prix.", session).status == "answer"
    result = live_pipeline.handle("And in 2022?", session)
    assert result.status == "answer" and result.params["limit"] == 5
    assert len(result.rows) == 5
    assert {row["Finishing_Order"] for row in result.rows} == {1, 2, 3, 4, 5}


def test_live_explicit_fastest_uses_minimum_stop_duration(live_pipeline):
    session = Session()
    assert live_pipeline.handle("What was the longest pit stop at the 2021 Monaco Grand Prix?", session).status == "answer"
    result = live_pipeline.handle("What about the fastest?", session)
    assert result.status == "answer" and result.params["slowest"] is False
    expected = live_pipeline.graph.run(
        "MATCH (p:PitStop)-[:FOR_RACE]->(:Race {raceId: $race_id}) "
        "RETURN min(p.milliseconds) AS minimum LIMIT 1", {"race_id": result.params["race_id"]})
    assert result.rows[0]["Milliseconds"] == expected[0]["minimum"]


def test_removed_metadata_does_not_query_or_clear_the_previous_context(conversation):
    pipeline,session,graph=conversation
    first=pipeline.handle('How many points did Norris score in 2023?',session)
    before=len(graph.calls)
    result=pipeline.handle('Which status descriptions mention gearbox?',session)
    assert result.status=='out_of_scope' and result.cypher is None and not result.rows
    assert len(graph.calls)==before
    follow=pipeline.handle('And in 2019?',session)
    assert follow.status=='answer' and follow.entities['driver_id']['value']==first.entities['driver_id']['value']
    assert follow.entities['driver_id']['source']=='cache'
    assert follow.params['year_from']==follow.params['year_to']==2019
