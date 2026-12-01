"""Dialogue behaviour from brief 1.b and the approved decisions. No database writes or LLM calls.

Needs data/gazetteer.json (built from the graph). The graph itself is faked here, so these
tests check understanding and routing, not Cypher. See test_templates.py for Cypher.
"""
import pytest

from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import API_ERROR, Pipeline
from acl_ms3.understanding.gazetteer import PATH, Gazetteer
from acl_ms3.understanding.session import Session

pytestmark = pytest.mark.skipif(not PATH.exists(), reason="data/gazetteer.json not built yet")


class FakeGraph:
    rows = [{"Value": 1}]

    def run(self, cypher, params):
        return self.rows

    def run_records(self, cypher, params):
        return []


def failing_chat(model, messages):
    raise ApiError("down")


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.load()


@pytest.fixture
def ask(gaz):
    pipeline = Pipeline(graph=FakeGraph(), gazetteer=gaz, chat=failing_chat, write_log=lambda r: None)
    session = Session()
    return lambda message: pipeline.handle(message, session, models=["groq:test"])


def labels(result):
    return {slot: info["label"] for slot, info in result.entities.items()}


def test_follow_ups_replace_only_the_named_slot(ask):
    ask("How many podiums did Leclerc get in 2022?")
    assert labels(ask("And in 2020?")) == {"driver_id": "Charles Leclerc", "year": "2020"}
    assert labels(ask("What about Norris?")) == {"driver_id": "Lando Norris", "year": "2020"}
    assert labels(ask("2021?")) == {"driver_id": "Lando Norris", "year": "2021"}
    third = ask("How many points did he score in 2019?")
    assert labels(third) == {"driver_id": "Lando Norris", "year": "2019"}
    assert third.entities["driver_id"]["source"] == "cache"


def test_out_of_scope_keeps_the_cache(ask):
    first = ask("How many points did Ferrari score in 2022?")
    off_topic = ask("What's the weather in Cairo?")
    assert off_topic.status == "out_of_scope" and off_topic.cypher is None
    assert off_topic.cache == first.cache
    assert labels(ask("And in 2023?")) == {"constructor_id": "Ferrari", "year": "2023"}


def test_pronoun_does_not_use_result_rows(ask):
    ask("Who won the 2019 German Grand Prix?")
    result = ask("How many points did he score in 2019?")
    assert result.status == "clarify" and "name the driver" in result.reply


def test_shared_surname_asks_then_remembers(ask):
    first = ask("How many wins does Schumacher have?")
    assert first.status == "clarify"
    assert {o["reply"] for o in first.clarification["options"]} == {
        "Michael Schumacher", "Ralf Schumacher", "Mick Schumacher"}
    assert labels(ask("Michael Schumacher")) == {"driver_id": "Michael Schumacher"}
    again = ask("How many podiums does Schumacher have?")
    assert labels(again) == {"driver_id": "Michael Schumacher"}


def test_season_narrows_a_surname(ask):
    assert labels(ask("How many wins did Hamilton get in 2019?"))["driver_id"] == "Lewis Hamilton"


def test_choice_inside_a_follow_up_keeps_the_context(ask):
    ask("How many podiums did Leclerc get in 2012?")
    assert ask("What about Schumacher?").status == "answer"   # only Michael raced in 2012
    ask("How many wins did Norris get?")
    ask("How many podiums did Leclerc get?")
    asked = ask("What about Verstappen?")
    assert asked.status == "clarify"
    chosen = ask(asked.clarification["options"][-1]["reply"])
    assert chosen.status == "answer" and chosen.intent == 'driver_performance'


def test_new_intent_keeps_the_cached_race(ask):
    ask("Who won the 2021 Italian Grand Prix?")
    result = ask("Who had the fastest pit stop?")
    assert result.intent == "pit_stops"
    assert labels(result)["race_id"] == "2021 Italian Grand Prix"


def test_typed_answer_completes_the_question(ask):
    asked = ask("Who won in 2019?")
    assert asked.status == "clarify"
    result = ask("German Grand Prix")
    assert result.template_id == "T_race_classification" and result.params["limit"] == 3
    assert labels(result)["race_id"] == "2019 German Grand Prix"


def test_new_question_does_not_inherit_optional_filters(ask):
    ask("How many wins did Leclerc have at Monza in 2019?")
    assert labels(ask("How many wins did Norris get?")) == {"driver_id": "Lando Norris"}


def test_prediction_returns_only_ids_and_grid(ask):
    result = ask("Predict Norris at the 2024 Miami Grand Prix from P3.")
    assert result.status == "prediction" and result.cypher is None
    assert set(result.prediction) == {"driver_id", "race_id", "grid"}
    assert result.prediction["grid"] == 3 and result.prediction["race_id"] is not None


def test_failed_model_call_shows_only_the_fixed_error_and_the_rows(ask):
    answer = ask("Who won the 2019 German Grand Prix?").answers[0]
    assert answer["error"] == API_ERROR and answer["used_fallback"]
    assert answer["text"].startswith("From the knowledge graph:")


@pytest.mark.parametrize("message", ["Who won the 2023 Austrian sprint?", "Who won the Champions League?",
                                     "Give me a cake recipe"])
def test_out_of_scope_examples(ask, message):
    assert ask(message).status == "out_of_scope"


def test_short_follow_up_after_a_failed_question_asks_instead_of_guessing(gaz):
    from acl_ms3.understanding import rules
    from acl_ms3.understanding.intents import Decision

    def classifier(extraction, cached):     # fails on one message, like an unsure model
        if "podiums did <driver>" in extraction.masked:
            return Decision(None, "unsure", "embedding", "margin too small")
        return rules.classify(extraction, cached)

    pipeline = Pipeline(graph=FakeGraph(), gazetteer=gaz, chat=failing_chat,
                        write_log=lambda r: None, classifier=classifier)
    session = Session()
    send = lambda m: pipeline.handle(m, session, models=["groq:test"])
    send("Who won the 2019 German Grand Prix?")
    assert send("How many podiums did Leclerc get in 2022?").status == "clarify"
    follow_up = send("And in 2020?")
    assert follow_up.status == "clarify" and follow_up.cypher is None
    assert "full question" in follow_up.reply
    assert send("Who won the 2021 Italian Grand Prix?").status == "answer"
    assert send("And in 2022?").status == "answer"


@pytest.mark.parametrize("first,second,template,param,value", [
    ("When did Lewis Hamilton pit at the 2021 Abu Dhabi Grand Prix?", "What about Verstappen?",
     "T_driver_pitstops_race", None, None),
    ("What was the longest pit stop at the 2021 Monaco Grand Prix?", "And in 2019?",
     "T_race_pitstop_extremes", "slowest", True),
    ("Which teams competed in 2010?", "And in 2012?", "T_season_participants", "kind", "team"),
    ("Which team scored the most points in 2019?", "And in 2021?",
     "T_season_constructor_points", "year", 2021),
    ("How many poles did Leclerc get in 2022?", "What about Norris?", "T_driver_poles", None, None),
])
def test_follow_up_keeps_the_same_kind_of_question(ask, first, second, template, param, value):
    assert ask(first).template_id == template
    result = ask(second)
    assert result.template_id == template, result.reply
    if param:
        assert result.params[param] == value


def test_follow_up_can_switch_query_when_it_names_something_new(ask):
    ask("Who won the 2019 German Grand Prix?")
    result = ask("What about Hamilton?")   # same race, now one driver's result
    assert result.template_id == "T_race_driver_result", result.reply
    assert labels(result)["driver_id"] == "Lewis Hamilton"


def test_who_won_a_season_offers_both_season_choices(ask):
    options = ask("Who won in 2019?").clarification["options"]
    assert [ask_reply["label"] for ask_reply in options] == [
        "Winner of every race in 2019", "Points leader of 2019"]
    assert ask(options[0]["reply"]).template_id == "T_season_winners"
