"""Recorded reasons must not become invented causes or outcomes; no live model calls."""
import pytest

from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval.neo4j_client import GraphClient
from acl_ms3.understanding.intents import LABELS
from acl_ms3.understanding.session import Session


@pytest.fixture(scope='module')
def pipeline():
    def offline(*args):
        raise ApiError('No live model calls')
    graph = GraphClient()
    yield Pipeline(graph=graph, chat=offline, write_log=lambda record: None)
    graph.close()


def test_ten_families_preserve_profiles_rankings_and_event_facts(pipeline):
    assert len(LABELS) == len(set(LABELS)) == 10
    cases = [
        ("What nationality is Alonso?", 'driver_performance', 'T_driver_profile'),
        ("Which team has the most wins?", 'constructor_performance', 'T_rank_constructors'),
        ("Where is Suzuka?", 'race_circuit_facts', 'T_circuit_profile'),
    ]
    for question, intent, template in cases:
        r = pipeline.handle(question, Session())
        assert (r.intent, r.template_id, r.status) == (intent, template, 'answer')


def test_issue_lookup_separates_withdrawal_from_mechanical_reason(pipeline):
    r = pipeline.handle('What issue was recorded for Tsunoda at Monza in 2021?', Session())
    assert r.status == 'answer' and r.intent == 'recorded_issues'
    assert [(x['Recorded_Reason'], x['Outcome_Code'], x['Recorded_Outcome']) for x in r.rows] == [
        ('Brakes', 'W', 'withdrawal')]
    assert 'not verified root causes' in r.scope_note
    r = pipeline.handle('Who retired at Monza in 2021?', Session())
    assert len(r.rows) == 4
    assert all(x['Outcome_Code'] == 'R' for x in r.rows)
    assert not any('Tsunoda' in x['Driver'] for x in r.rows)


def test_issue_filters_follow_up_and_reset_on_topic_switch(pipeline):
    session = Session()
    first = pipeline.handle('Which races had Engine issues for Lewis Hamilton in 2016?', session)
    assert first.status == 'answer' and first.params['issue_statuses'] == ['Engine']
    next_year = pipeline.handle('And in 2017?', session)
    assert next_year.params['issue_statuses'] == ['Engine']
    assert next_year.params['year_from'] == next_year.params['year_to'] == 2017
    gearbox = pipeline.handle('What Gearbox issues were recorded for Ferrari in 2022?', session)
    assert gearbox.params['issue_statuses'] == ['Gearbox']
    assert gearbox.params['driver_id'] is None
    assert gearbox.params['issue_outcome'] is None
    profile = pipeline.handle("What is Alonso's nationality?", session)
    assert profile.template_id == 'T_driver_profile'
    assert 'issue_statuses' not in session.query_options


def test_ambiguous_reason_stays_ambiguous_and_disqualification_is_separate(pipeline):
    r = pipeline.handle('Which races had Disqualified issues for Leclerc in 2023?', Session())
    assert r.status == 'answer'
    assert all(x['Outcome_Code'] == 'D' and x['Reason_Ambiguous']
               and x['Reason_Group'] == 'other_or_ambiguous' for x in r.rows)


def test_issues_do_not_silently_ignore_requested_filters(pipeline):
    for question in [
        'What is Ferrari mechanical failure rate in 2022?',
        'Compare Ferrari recorded issues in 2014-2021 versus 2022-2024.',
        'What issues were recorded for Ferrari and Mercedes in 2022?',
    ]:
        r = pipeline.handle(question, Session())
        assert r.status == 'unsupported' and r.rows == [] and r.cypher is None
    r = pipeline.handle('What issue was recorded for Gasly at Monza?', Session())
    assert r.status == 'clarify' and r.clarification['slot'] == 'year'


def test_issue_comparison_is_counts_per_season_and_entry_grain(pipeline):
    r = pipeline.handle('Compare Ferrari recorded issues between 2022 and 2023.', Session())
    assert r.status == 'answer' and r.template_id == 'T_issue_comparison'
    assert {row['Year'] for row in r.rows} == {2022, 2023}
    assert all(row['Entry_Count'] > 0 for row in r.rows)
    assert 'not failure probabilities' in r.scope_note


@pytest.mark.parametrize('question,statuses', [
    ('Which races had disqualifications for Leclerc in 2023?', ['Disqualified']),
    ('Which races had collisions for Hamilton in 2021?', ['Collision']),
    ('Which races had tyre issues for Lewis Hamilton?', ['Tyre']),
    ('Which races had withdrawals for Leclerc?', ['Withdrew']),
])
def test_recorded_issue_word_forms_keep_the_requested_filter(pipeline, question, statuses):
    r = pipeline.handle(question, Session())
    assert r.intent == 'recorded_issues'
    assert r.params['issue_statuses'] == statuses
    assert all(row['Recorded_Reason'] in statuses for row in r.rows)
