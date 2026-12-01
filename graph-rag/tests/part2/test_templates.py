"""Every template: static safety, read-only Neo4j execution, and an empty-result case."""
import os
import re

import pytest

from acl_ms3 import config  # noqa: F401
from acl_ms3.retrieval import subgraph
from acl_ms3.retrieval.templates import TEMPLATES

# Real graph IDs (same as the CSV ids). Races are looked up by name and year.
HAMILTON, VERSTAPPEN, LECLERC, BOTTAS, NORRIS, NOBODY = 1, 830, 844, 822, 846, -1
MCLAREN, WILLIAMS, FERRARI, REDBULL, MERCEDES = 1, 3, 6, 9, 131
MONACO = 6
RACE = "race:"
GERMAN19, MONZA21, QATAR23 = (RACE + "2019 German Grand Prix", RACE + "2021 Italian Grand Prix",
                              RACE + "2023 Qatar Grand Prix")
OLD = RACE + "1990 British Grand Prix"        # no pit, qualifying or fastest-lap data

REAL = {
    "T_driver_stats": {"driver_id": HAMILTON, "year_from": 2019, "year_to": 2019},
    "T_driver_results_list": {"driver_id": NORRIS, "year_from": 2023, "year_to": 2023},
    "T_driver_points_by_season": {"driver_id": LECLERC},
    "T_constructor_stats": {"constructor_id": MERCEDES, "year_from": 2014, "year_to": 2021},
    'T_issue_summary': {"constructor_id": WILLIAMS, "year_from": 2021, "year_to": 2021},
    "T_constructor_points_split": {"constructor_id": REDBULL, "year_from": 2023, "year_to": 2023},
    "T_constructor_points_by_season": {"constructor_id": MCLAREN, "year_from": 2018, "year_to": 2024},
    "T_h2h_teammates": {"driver_id": HAMILTON, "driver2_id": BOTTAS, "constructor_id": MERCEDES},
    "T_h2h_drivers_totals": {"driver_id": HAMILTON, "driver2_id": VERSTAPPEN},
    "T_h2h_drivers_grid": {"driver_id": HAMILTON, "driver2_id": BOTTAS, "year_from": 2019, "year_to": 2019},
    "T_h2h_constructors": {"constructor_id": FERRARI, "constructor2_id": MERCEDES, "year_from": 2022, "year_to": 2022},
    "T_race_classification": {"race_id": GERMAN19, "limit": 3},
    "T_race_driver_result": {"race_id": GERMAN19, "driver_id": VERSTAPPEN},
    "T_race_team_result": {"race_id": GERMAN19, "constructor_id": MERCEDES},
    'T_issue_event': {"race_id": GERMAN19},
    "T_race_fastest_lap": {"race_id": GERMAN19},
    "T_race_details": {"race_id": GERMAN19},
    "T_circuit_profile": {"circuit_id": MONACO},
    "T_circuit_winners": {"circuit_id": MONACO, "year_from": 2015, "year_to": 2024},
    "T_circuit_search": {"country": "Italy"},
    "T_race_qualifying": {"race_id": QATAR23},
    "T_driver_qualifying_race": {"race_id": MONZA21, "driver_id": HAMILTON},
    "T_driver_poles": {"driver_id": VERSTAPPEN, "year_from": 2023, "year_to": 2023},
    "T_driver_q3": {"driver_id": NORRIS, "year_from": 2023, "year_to": 2023},
    "T_race_grid_gains": {"race_id": MONZA21},
    "T_race_pitstop_extremes": {"race_id": QATAR23},
    "T_race_pitstops": {"race_id": QATAR23},
    "T_race_pitstop_average": {"race_id": QATAR23},
    "T_driver_pitstops_race": {"race_id": QATAR23, "driver_id": VERSTAPPEN},
    "T_driver_pitstops_season": {"driver_id": VERSTAPPEN, "year": 2023},
    "T_team_pitstops_race": {"race_id": QATAR23, "constructor_id": REDBULL},
    "T_season_calendar": {"year": 2021},
    "T_season_driver_points": {"year": 2016},
    "T_season_constructor_points": {"year": 2019},
    "T_season_winners": {"year": 2012},
    "T_season_participants": {"year": 2010, "kind": "team"},
    "T_team_changes": {"year_from": 2020, "year_to": 2021},
    "T_driver_profile": {"driver_id": HAMILTON},
    "T_driver_search": {"nationality": "Finnish"},
    "T_driver_teams": {"driver_id": HAMILTON},
    "T_driver_career_span": {"driver_id": HAMILTON},
    "T_constructor_profile": {"constructor_id": MERCEDES},
    "T_constructor_drivers": {"constructor_id": REDBULL, "year_from": 2019, "year_to": 2019},
    "T_constructor_search": {"nationality": "Italian"},
    "T_drivers_for_both": {"constructor_id": FERRARI, "constructor2_id": MCLAREN},
    "T_rank_drivers": {"metric": "wins", "circuit_id": MONACO},
    "T_rank_constructors": {"metric": "wins"},
    "T_pre_driver_circuit_record": {"driver_id": HAMILTON, "circuit_id": MONACO, "before_date": "2020-01-01"},
    "T_pre_constructor_reliability": {"constructor_id": WILLIAMS, "before_date": "2021-01-01", "since_date": "2019-01-01"},
    "T_pre_driver_recent_results": {"driver_id": NORRIS, "before_date": "2024-05-05"},
}
EMPTY = {
    "T_driver_stats": {"driver_id": HAMILTON, "year_from": 1960, "year_to": 1960},
    "T_driver_results_list": {"driver_id": HAMILTON, "year_from": 1960, "year_to": 1960},
    "T_driver_points_by_season": {"driver_id": NOBODY},
    "T_constructor_stats": {"constructor_id": MERCEDES, "year_from": 1980, "year_to": 1981},
    'T_issue_summary': {"constructor_id": MERCEDES, "year_from": 1980, "year_to": 1981},
    "T_constructor_points_split": {"constructor_id": MERCEDES, "year_from": 1980, "year_to": 1981},
    "T_constructor_points_by_season": {"constructor_id": MERCEDES, "year_from": 1980, "year_to": 1981},
    "T_h2h_teammates": {"driver_id": HAMILTON, "driver2_id": NOBODY},
    "T_h2h_drivers_totals": {"driver_id": HAMILTON, "driver2_id": BOTTAS, "year_from": 1960, "year_to": 1960},
    "T_h2h_drivers_grid": {"driver_id": HAMILTON, "driver2_id": NOBODY},
    "T_h2h_constructors": {"constructor_id": FERRARI, "constructor2_id": MERCEDES, "year_from": 1980, "year_to": 1981},
    "T_race_classification": {"race_id": -1},
    "T_race_driver_result": {"race_id": GERMAN19, "driver_id": NOBODY},
    "T_race_team_result": {"race_id": GERMAN19, "constructor_id": -1},
    'T_issue_event': {"race_id": -1},
    "T_race_fastest_lap": {"race_id": OLD},
    "T_race_details": {"race_id": -1},
    "T_circuit_profile": {"circuit_id": -1},
    "T_circuit_winners": {"circuit_id": MONACO, "year_from": 2025, "year_to": 2030},
    "T_circuit_search": {"country": "Egypt"},
    "T_race_qualifying": {"race_id": -1},
    "T_driver_qualifying_race": {"race_id": MONZA21, "driver_id": NOBODY},
    "T_driver_poles": {"driver_id": VERSTAPPEN, "year_from": 1960, "year_to": 1960},
    "T_driver_q3": {"driver_id": HAMILTON, "year_from": 1994, "year_to": 2005},
    "T_race_grid_gains": {"race_id": -1},
    "T_race_pitstop_extremes": {"race_id": OLD},
    "T_race_pitstops": {"race_id": OLD},
    "T_race_pitstop_average": {"race_id": OLD},          # must not report an average of 0
    "T_driver_pitstops_race": {"race_id": QATAR23, "driver_id": NOBODY},
    "T_driver_pitstops_season": {"driver_id": HAMILTON, "year": 2008},
    "T_team_pitstops_race": {"race_id": OLD, "constructor_id": WILLIAMS},
    "T_season_calendar": {"year": 2031},
    "T_season_driver_points": {"year": 2031},
    "T_season_constructor_points": {"year": 2031},
    "T_season_winners": {"year": 2031},
    "T_season_participants": {"year": 2031},
    "T_team_changes": {"year_from": 2030, "year_to": 2031},
    "T_driver_profile": {"driver_id": NOBODY},
    "T_driver_search": {"nationality": "Egyptian"},
    "T_driver_teams": {"driver_id": NOBODY},
    "T_driver_career_span": {"driver_id": NOBODY},
    "T_constructor_profile": {"constructor_id": -1},
    "T_constructor_drivers": {"constructor_id": REDBULL, "year_from": 1960, "year_to": 1960},
    "T_constructor_search": {"nationality": "Egyptian"},
    "T_drivers_for_both": {"constructor_id": FERRARI, "constructor2_id": -1},
    "T_rank_drivers": {"metric": "wins", "nationality": "Egyptian"},
    "T_rank_constructors": {"metric": "wins", "nationality": "Egyptian"},
    "T_pre_driver_circuit_record": {"driver_id": HAMILTON, "circuit_id": MONACO, "before_date": "1990-01-01"},
    "T_pre_constructor_reliability": {"constructor_id": WILLIAMS, "before_date": "1950-01-01"},
    "T_pre_driver_recent_results": {"driver_id": NORRIS, "before_date": "2019-01-01"},
}

REAL.update({
    "T_issue_events": {"driver_id": HAMILTON, "issue_statuses": ["Engine"]},
    "T_issue_comparison": {"constructor_id": FERRARI, "year_from": 2022, "year_to": 2023},
})
EMPTY.update({
    "T_issue_events": {"driver_id": NOBODY},
    "T_issue_comparison": {"constructor_id": NOBODY, "year_from": 2022, "year_to": 2023},
})


def test_every_template_has_both_cases():
    assert set(REAL) == set(EMPTY) == set(TEMPLATES)


@pytest.mark.parametrize("template", TEMPLATES.values(), ids=lambda t: t.id)
def test_static_rules(template):
    declared = set(template.required) | set(template.optional) | set(template.defaults)
    for cypher in filter(None, (template.cypher, template.graph_cypher)):
        assert re.search(r"LIMIT\s+(\d+|\$limit)\s*$", cypher.strip()), "must end with LIMIT"
        assert set(re.findall(r"\$(\w+)", cypher)) <= declared
        assert not re.search(r"\b(CREATE|MERGE|DELETE|SET|REMOVE|DROP)\b", cypher), "read only"


needs_graph = pytest.mark.skipif(not os.getenv("NEO4J_URI"), reason="no Neo4j settings")


@pytest.fixture(scope="module")
def graph():
    from acl_ms3.retrieval.neo4j_client import GraphClient

    client = GraphClient()
    client.run("RETURN 1 AS ok LIMIT 1")
    yield client
    client.close()


def resolve(graph, slots):
    out = dict(slots)
    value = out.get("race_id")
    if isinstance(value, str):
        year, name = value.removeprefix(RACE).split(" ", 1)
        rows = graph.run("MATCH (r:Race {year: $year, name: $name}) RETURN r.raceId AS id LIMIT 2",
                         {"year": int(year), "name": name})
        assert len(rows) == 1
        out["race_id"] = rows[0]["id"]
    return out


@needs_graph
@pytest.mark.parametrize("template_id", TEMPLATES)
def test_real_parameters_return_rows(graph, template_id):
    template = TEMPLATES[template_id]
    params = template.params(resolve(graph, REAL[template_id]))
    rows = graph.run(template.cypher, params)
    assert rows, "expected data"
    if template.graph_cypher:
        drawn = subgraph.build(graph.run_records(template.graph_cypher, params))
        assert drawn["nodes"] and drawn["edges"] and drawn["statements"]


@needs_graph
@pytest.mark.parametrize("template_id", [t for t in TEMPLATES if EMPTY.get(t) is not None])
def test_empty_result(graph, template_id):
    template = TEMPLATES[template_id]
    assert graph.run(template.cypher, template.params(resolve(graph, EMPTY[template_id]))) == []


@needs_graph
@pytest.mark.parametrize("template_id,extra", [
    ("T_pre_driver_circuit_record", {"driver_id": HAMILTON, "circuit_id": MONACO}),
    ("T_pre_driver_recent_results", {"driver_id": NORRIS}),
    ("T_pre_constructor_reliability", {"constructor_id": WILLIAMS}),
])
def test_pre_race_facts_exclude_the_scored_race(graph, template_id, extra):
    """Using a race's own date must give nothing from that day or later."""
    cut = "2019-05-26"                                   # the 2019 Monaco Grand Prix
    template = TEMPLATES[template_id]
    row = graph.run(template.cypher, template.params({**extra, "before_date": cut}))[0]
    latest = row.get("Date") or row.get("Last_Race_Date")
    assert (latest < cut) if latest else (row["Last_Season"] < 2019)
