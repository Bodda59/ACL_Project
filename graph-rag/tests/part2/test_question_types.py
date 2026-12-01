"""Each retrieval intent covers different questions on read-only Neo4j.

The intent is supplied directly, so this tests entities, routing and Cypher, NOT the
classifiers. (The classifiers are measured on the teammate's frozen test set.)
"""
import os

import pytest

from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval.templates import PRE_RACE_TEMPLATES, TEMPLATES
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.intents import LABELS, Decision
from acl_ms3.understanding.session import Session

QUESTIONS = {'driver_performance': [('How many points did Norris score in 2023?', 'T_driver_stats'),
                        ("What is Alonso's average finish at Monaco?", 'T_driver_stats'),
                        ("Show Piastri's results in every race of 2023.", 'T_driver_results_list'),
                        ('How many points did Leclerc score in each season?', 'T_driver_points_by_season'),
                        ("What is Hamilton's nationality in 2020?", None),
                        ("What is Alonso's nationality?", 'T_driver_profile'),
                        ('Which teams did Perez drive for?', 'T_driver_teams'),
                        ('When did Raikkonen make his debut and when was his last race?',
                         'T_driver_career_span'),
                        ('Which drivers are Finnish?', 'T_driver_search'),
                        ('Which drivers were born in 1997?', 'T_driver_search'),
                        ('Who has the most wins in F1 history?', 'T_rank_drivers'),
                        ('Who has the most pole positions?', 'T_rank_drivers'),
                        ('Who has won the most races at Monaco?', 'T_rank_drivers'),
                        ('Who scored the most points between 2014 and 2020?', 'T_rank_drivers')],
 'recorded_issues': [('How many times did Ocon retire in 2021, and why?', 'T_issue_summary'),
                     ('Why did Haas cars retire in 2023?', 'T_issue_summary'),
                     ('Who retired from the 2022 Bahrain Grand Prix, and why?', 'T_issue_event'),
                     ('What issue was recorded for Gasly at Monza in 2021?', 'T_issue_event'),
                     ('What were the most common recorded issues for Ferrari in 2022?', 'T_issue_summary'),
                     ('Which races had Engine issues for Lewis Hamilton?', 'T_issue_events'),
                     ('Compare Ferrari recorded issues between 2022 and 2023.', 'T_issue_comparison')],
 'constructor_performance': [('How many points did McLaren score in 2024?', 'T_constructor_stats'),
                             ('How reliable was Williams between 2014 and 2021?', 'T_constructor_stats'),
                             ("How were Red Bull's 2023 points split between its drivers?",
                              'T_constructor_points_split'),
                             ('How many points did Aston Martin score each season from 2021 to 2024?',
                              'T_constructor_points_by_season'),
                             ('What nationality is Ferrari?', 'T_constructor_profile'),
                             ('Which constructors are Italian?', 'T_constructor_search'),
                             ('Who drove for Red Bull in 2019?', 'T_constructor_drivers'),
                             ('Which drivers raced for both Ferrari and McLaren?', 'T_drivers_for_both'),
                             ('Which team has the most wins?', 'T_rank_constructors')],
 'head_to_head': [('Who finished ahead more often, Norris or Ricciardo at McLaren?', 'T_h2h_teammates'),
                  ("Compare Ayrton Senna's and Prost's career wins and podiums.", 'T_h2h_drivers_totals'),
                  ('Who started ahead more often in 2023, Russell or Lewis Hamilton?', 'T_h2h_drivers_grid'),
                  ('Compare Ferrari and Mercedes points in 2022.', 'T_h2h_constructors')],
 'race_circuit_facts': [('Who won the 2019 German Grand Prix?', 'T_race_classification'),
                        ('Where did Albon finish at the 2020 Tuscan Grand Prix?', 'T_race_driver_result'),
                        ("How did Ferrari's drivers finish at the 2022 Monaco Grand Prix?",
                         'T_race_team_result'),
                        ('Who set the fastest lap at the 2019 Italian Grand Prix?', 'T_race_fastest_lap'),
                        ('When was the 2019 German Grand Prix held, and which round was it?',
                         'T_race_details'),
                        ('Where is Suzuka?', 'T_circuit_profile'),
                        ('How many races were held at Monza between 2010 and 2020?', 'T_circuit_profile'),
                        ('Which circuits are in Italy?', 'T_circuit_search'),
                        ('Who won at Interlagos each year since 2015?', 'T_circuit_winners')],
 'qualifying_grid': [('Who took pole for the 2023 Japanese Grand Prix?', 'T_race_qualifying'),
                     ("What were Leclerc's qualifying times at the 2019 Italian Grand Prix?",
                      'T_driver_qualifying_race'),
                     ('How many poles did Max Verstappen get in 2023?', 'T_driver_poles'),
                     ('How many times did Hulkenberg reach Q3 in 2023?', 'T_driver_q3'),
                     ('Which driver gained the most places from the grid at Monza in 2021?',
                      'T_race_grid_gains'),
                     ('How many places did Perez gain at the 2022 Saudi Arabian Grand Prix?',
                      'T_race_grid_gains')],
 'pit_stops': [('What was the fastest pit stop at the 2023 Qatar Grand Prix?', 'T_race_pitstop_extremes'),
               ('How many stops did each driver make at the 2021 Hungarian Grand Prix?', 'T_race_pitstops'),
               ('What was the average number of stops at the 2022 Spanish Grand Prix?',
                'T_race_pitstop_average'),
               ('When did Lewis Hamilton pit at the 2021 Abu Dhabi Grand Prix?', 'T_driver_pitstops_race'),
               ('How many pit stops did Alonso make in 2023?', 'T_driver_pitstops_season'),
               ("How quick were Red Bull's pit stops at the 2023 Qatar Grand Prix?", 'T_team_pitstops_race')],
 'season_overview': [('List the 2021 races in order.', 'T_season_calendar'),
                     ('What was round 5 of the 2021 season?', 'T_season_calendar'),
                     ('Who scored the most Grand Prix points in 2016?', 'T_season_driver_points'),
                     ('Which team scored the most points in 2019?', 'T_season_constructor_points'),
                     ('Who won each race in 2012?', 'T_season_winners'),
                     ('Which teams competed in 2010?', 'T_season_participants'),
                     ('Which drivers changed teams between 2020 and 2021?', 'T_team_changes')]}
# Hamilton + a season resolves to Lewis, but a profile cannot be filtered by season.
NOT_ANSWERABLE = {"What is Hamilton's nationality in 2020?": "unsupported"}


def cases():
    return [(intent, question, template) for intent, pairs in QUESTIONS.items()
            for question, template in pairs]


def test_at_least_four_per_intent_and_every_chat_template_reached():
    assert set(QUESTIONS) == set(LABELS) - {"podium_prediction", "out_of_scope"}
    assert all(len({q for q, t in pairs if t}) >= 4 for pairs in QUESTIONS.values())
    reached = {t for _, _, t in cases() if t}
    assert reached == set(TEMPLATES) - {t.id for t in PRE_RACE_TEMPLATES}


@pytest.fixture(scope="module")
def parts():
    if not os.getenv("NEO4J_URI"):
        pytest.skip("no Neo4j settings")
    from acl_ms3.retrieval.neo4j_client import GraphClient

    client = GraphClient()
    yield client, Gazetteer.load()
    client.close()


def no_model(model, messages):
    raise ApiError("tests call no model")


@pytest.mark.parametrize("intent,question,template", cases(), ids=[c[1] for c in cases()])
def test_question(parts, intent, question, template):
    graph, gaz = parts
    pipeline = Pipeline(graph=graph, gazetteer=gaz, chat=no_model, write_log=lambda r: None,
                        classifier=lambda ex, cached: Decision(intent, "classified", "rules", "given"))
    result = pipeline.handle(question, Session())
    if template is None:
        assert result.status == NOT_ANSWERABLE[question], result.reply
        return
    assert (result.status, result.template_id) == ("answer", template), (result.reply, result.entities)
    assert result.rows
