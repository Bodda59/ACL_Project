"""Qualifying coverage is not an inferred penalty or failure to qualify.

Live checks use unchanged MS2 records, read-only. No LLM calls or model downloads.
"""
import os

import pytest

from acl_ms3.llm import fallback, prompts
from acl_ms3.retrieval.templates import QUALIFYING_SCOPE, TEMPLATES


def test_missing_qualifying_position_is_dataset_availability_in_fallback():
    answer = fallback.describe(
        [{"Driver": "Example", "Qualifying_Position": None, "Starting_Grid": 7}],
        QUALIFYING_SCOPE,
    )
    assert "Qualifying Position: not available in our dataset" in answer
    assert "Starting Grid: 7" in answer
    assert "reason" in answer and "does not identify a penalty" in answer


def test_prompt_receives_missing_data_rules_and_explicit_status_without_guessing():
    messages = prompts.build("Where did this driver qualify?", "qualifying_grid", {},
                             [{"Qualifying_Position": None, "Starting_Grid": None,
                               "Recorded_Result_Status": ["Did not qualify"]}],
                             QUALIFYING_SCOPE)
    context = messages[-1]["content"]
    assert '"Qualifying_Position": null' in context
    assert '"Recorded_Result_Status": ["Did not qualify"]' in context
    assert 'say "Qualifying position is not available in our dataset."' in context
    assert "Use explicit recorded facts only" in context


@pytest.fixture(scope="module")
def graph():
    if not os.getenv("NEO4J_URI"):
        pytest.skip("no Neo4j settings")
    from acl_ms3.retrieval.neo4j_client import GraphClient

    client = GraphClient()
    yield client
    client.close()


def query(graph, template_id, **slots):
    template = TEMPLATES[template_id]
    return graph.run(template.cypher, template.params(slots))


def test_positions_remain_distinct_when_q3_time_is_missing(graph):
    # Alonso: 2008 Australia, position 12 in qualifying, recorded grid 11.
    row = query(graph, "T_driver_qualifying_race", race_id=18, driver_id=4)[0]
    assert row["Qualifying_Position"] == 12 and row["Starting_Grid"] == 11
    assert row["Q2"] is not None and row["Q3"] is None
    assert row["Source"] == "qualifying data"


def test_old_format_keeps_qualifying_position_despite_missing_later_times(graph):
    # Suzuki: 1995 Japan, recorded qualifying position but no positive grid slot.
    row = query(graph, "T_driver_qualifying_race", race_id=255, driver_id=88)[0]
    assert row["Qualifying_Position"] == 13
    assert row["Q2"] is None and row["Q3"] is None
    assert row["Starting_Grid"] is None  # never display 0 as a numbered position


def test_missing_individual_record_is_returned_even_when_race_has_qualifying(graph):
    # Sospiri: 1997 Australia. Other drivers have qualifying records; he does not.
    row = query(graph, "T_driver_qualifying_race", race_id=207, driver_id=80)[0]
    assert row["Qualifying_Position"] is None and row["Starting_Grid"] == 23
    assert row["Recorded_Result_Status"] == ["Did not qualify"]
    assert row["Source"] == "qualifying record unavailable in this dataset"


def test_explicit_did_not_qualify_status_survives_zero_grid(graph):
    row = query(graph, "T_driver_qualifying_race", race_id=134, driver_id=49)[0]
    assert row["Qualifying_Position"] is None and row["Starting_Grid"] is None
    assert row["Recorded_Result_Status"] == ["Did not qualify"]


def test_race_list_includes_missing_individual_without_substituting_grid(graph):
    rows = query(graph, "T_race_qualifying", race_id=207, limit=25)
    row = next(r for r in rows if r["Driver"] == "Vincenzo Sospiri")
    assert row["Qualifying_Position"] is None and row["Starting_Grid"] == 23
    assert row["Recorded_Result_Status"] == ["Did not qualify"]
    assert all("Position" not in r for r in rows)
    assert any(r["Qualifying_Position"] is not None for r in rows)


def test_old_race_grid_is_never_labelled_as_qualifying_position(graph):
    race = graph.run("MATCH (r:Race {year:1990, name:'British Grand Prix'}) "
                     "RETURN r.raceId AS id LIMIT 1")[0]["id"]
    rows = query(graph, "T_race_qualifying", race_id=race, limit=25)
    assert rows and all(r["Qualifying_Position"] is None for r in rows)
    assert any(r["Starting_Grid"] == 1 for r in rows)
