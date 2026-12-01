"""Read-only query facts checked independently against unchanged MS2 CSVs.

These checks bypass intent classification and never call an LLM. They supplement
the existing every-template real/empty checks with actual values and filter checks.
"""
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path

import pytest

from acl_ms3.config import ROOT
from acl_ms3.retrieval.templates import NOT_A_START, TEMPLATES


@pytest.fixture(scope="module")
def data():
    folder = Path(os.getenv("MS2_DATA_DIR", str(ROOT.parent / "ACL-MS2/data")))
    if not folder.exists():
        pytest.skip("MS2 CSV directory unavailable")
    names = ("drivers", "constructors", "circuits", "races", "results", "qualifying", "pit_stops", "status", "seasons")
    tables = {}
    numeric = {"driverId", "constructorId", "circuitId", "raceId", "resultId", "qualifyId", "statusId",
               "year", "round", "grid", "position", "positionOrder", "rank", "laps", "stop", "lap", "milliseconds"}
    for name in names:
        with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = []
            for raw in csv.DictReader(handle):
                row = {k: None if v in ("", "\\N") else v for k, v in raw.items()}
                for key in numeric & row.keys():
                    if row[key] is not None:
                        row[key] = int(row[key])
                if "points" in row:
                    row["points"] = float(row["points"])
                rows.append(row)
            tables[name] = rows
    for name, key in (("drivers", "driverId"), ("constructors", "constructorId"),
                      ("races", "raceId"), ("status", "statusId")):
        tables[name + "_by_id"] = {r[key]: r for r in tables[name]}
    return tables


@pytest.fixture(scope="module")
def graph():
    if not os.getenv("NEO4J_URI"):
        pytest.skip("Neo4j settings unavailable")
    from acl_ms3.retrieval.neo4j_client import GraphClient
    client = GraphClient()
    yield client
    client.close()


def run(graph, template, **slots):
    t = TEMPLATES[template]
    return graph.run(t.cypher, t.params(slots))


def selected(data, slots):
    rows = []
    for row in data["results"]:
        race = data["races_by_id"][row["raceId"]]
        if slots.get("driver_id") is not None and row["driverId"] != slots["driver_id"]:
            continue
        if slots.get("constructor_id") is not None and row["constructorId"] != slots["constructor_id"]:
            continue
        if slots.get("circuit_id") is not None and race["circuitId"] != slots["circuit_id"]:
            continue
        if slots.get("year_from") is not None and race["year"] < slots["year_from"]:
            continue
        if slots.get("year_to") is not None and race["year"] > slots["year_to"]:
            continue
        rows.append(row)
    return rows


def name(data, kind, entity_id):
    row = data[kind + "_by_id"][entity_id]
    return row["forename"] + " " + row["surname"] if kind == "drivers" else row["name"]


def metric(data, rows, which, team=False):
    if which == "points":
        return sum(r["points"] for r in rows)
    if which == "podiums":
        qualifying = [r for r in rows if r["position"] is not None and r["position"] <= 3]
        return len(qualifying) if team else len({r["raceId"] for r in qualifying})
    qualifies = {
        "wins": lambda r: r["position"] == 1,
        "poles": lambda r: r["grid"] == 1,
        "fastest_laps": lambda r: r["rank"] == 1,
        "starts": lambda r: data["status_by_id"][r["statusId"]]["status"] not in NOT_A_START,
    }[which]
    return len({r["raceId"] for r in rows if qualifies(r)})


@pytest.mark.parametrize("slots", [
    {"driver_id": 846, "year_from": 2023, "year_to": 2023},
    {"driver_id": 1, "year_from": 2014, "year_to": 2020, "circuit_id": 6},
    {"driver_id": 579, "year_from": 1954, "year_to": 1957},
    {"driver_id": 4, "constructor_id": 1, "year_from": 2007, "year_to": 2007},
])
def test_driver_totals_preserve_filters_and_shared_drive_conventions(graph, data, slots):
    rows = selected(data, slots)
    got = run(graph, "T_driver_stats", **slots)[0]
    assert got["Entries"] == len({r["raceId"] for r in rows})
    for field, key in (("Starts", "starts"), ("Wins", "wins"), ("Podiums", "podiums"), ("Points", "points")):
        assert got[field] == pytest.approx(metric(data, rows, key))
    assert got["Average_Finishing_Order"] == pytest.approx(sum(r["positionOrder"] for r in rows) / len(rows), abs=0.00501)


@pytest.mark.parametrize("slots", [
    {"constructor_id": 131, "year_from": 2014, "year_to": 2021},
    {"constructor_id": 6, "year_from": 1954, "year_to": 1957},
    {"constructor_id": 1, "circuit_id": 6, "year_from": 2010, "year_to": 2024},
])
def test_constructor_totals_and_reliability(graph, data, slots):
    rows = selected(data, slots)
    got = run(graph, "T_constructor_stats", **slots)[0]
    classified = sum(data["status_by_id"][r["statusId"]]["status"] == "Finished" or
                     data["status_by_id"][r["statusId"]]["status"].startswith("+") for r in rows)
    assert got["Car_Entries"] == len(rows) and got["Classified"] == classified
    assert got["Classified_Finish_Rate"] == pytest.approx(classified / len(rows), abs=0.000051)
    assert got["Wins"] == metric(data, rows, "wins", team=True)
    assert got["Podium_Finishes"] == metric(data, rows, "podiums", team=True)
    assert got["Points"] == pytest.approx(metric(data, rows, "points", team=True))


@pytest.mark.parametrize("team", [False, True])
@pytest.mark.parametrize("which", ["wins", "points", "podiums", "poles", "starts", "fastest_laps"])
@pytest.mark.parametrize("span", [(1950, 1960), (2014, 2024)])
def test_rankings_match_independent_csv_grouping(graph, data, team, which, span):
    slots = {"year_from": span[0], "year_to": span[1]}
    grouped = defaultdict(list)
    for row in selected(data, slots):
        grouped[row["constructorId"] if team else row["driverId"]].append(row)
    expected = [(name(data, "constructors" if team else "drivers", key), metric(data, rs, which, team))
                for key, rs in grouped.items()]
    expected = sorted((x for x in expected if x[1] > 0), key=lambda x: (-x[1], x[0]))[:5]
    actual = run(graph, "T_rank_constructors" if team else "T_rank_drivers", metric=which, **slots)
    assert [(r["Constructor" if team else "Driver"], r["Value"]) for r in actual] == expected


@pytest.mark.parametrize("team", [False, True])
def test_yearly_points_have_correct_years_and_values(graph, data, team):
    slots = {"constructor_id": 6} if team else {"driver_id": 4}
    expected = defaultdict(float)
    for row in selected(data, slots):
        expected[data["races_by_id"][row["raceId"]]["year"]] += row["points"]
    actual = run(graph, "T_constructor_points_by_season" if team else "T_driver_points_by_season", **slots)
    assert {r["Year"]: r["Grand_Prix_Points"] for r in actual} == dict(expected)


@pytest.mark.parametrize("race_id", [841, 852, 883, 1070])
def test_pit_average_includes_zero_stop_finishers_but_not_other_drivers(graph, data, race_id):
    finishers = {r["driverId"] for r in data["results"] if r["raceId"] == race_id and
                 (data["status_by_id"][r["statusId"]]["status"] == "Finished" or
                  data["status_by_id"][r["statusId"]]["status"].startswith("+"))}
    stops = Counter(r["driverId"] for r in data["pit_stops"] if r["raceId"] == race_id)
    assert stops and finishers
    got = run(graph, "T_race_pitstop_average", race_id=race_id)[0]
    assert got["Classified_Finishers"] == len(finishers)
    assert got["Stops_By_Classified_Finishers"] == sum(stops[d] for d in finishers)
    assert got["Finishers_With_No_Stop"] == sum(stops[d] == 0 for d in finishers)
    assert got["Average_Stops_Per_Classified_Finisher"] == pytest.approx(sum(stops[d] for d in finishers)/len(finishers), abs=0.00501)


def test_circuit_winner_graph_covers_the_same_rows_as_the_table(graph):
    t = TEMPLATES["T_circuit_winners"]
    params = t.params({"circuit_id": 14})  # Monza, full history: more than ten rows
    rows = graph.run(t.cypher, params)
    records = graph.run_records(t.graph_cypher, params)
    pairs = {(node["year"], node["name"]) for record in records for node in record["nodes"] if "Race" in node.labels}
    assert pairs == {(r["Year"], r["Race"]) for r in rows}


def test_old_race_qualifying_fallback_graph_matches_grid_drivers(graph, data):
    race = next(r for r in data["races"] if r["year"] == 1990 and r["name"] == "British Grand Prix")
    t = TEMPLATES["T_race_qualifying"];params = t.params({"race_id": race["raceId"], "limit": 10})
    rows = graph.run(t.cypher, params)
    records = graph.run_records(t.graph_cypher, params)
    drivers = {n["forename"] + " " + n["surname"] for record in records for n in record["nodes"] if "Driver" in n.labels}
    assert drivers == {r["Driver"] for r in rows}


def test_driver_qualifying_fallback_graph_uses_recorded_result_source(graph, data):
    race = next(r for r in data["races"] if r["year"] == 1990 and r["name"] == "British Grand Prix")
    driver = next(r["driverId"] for r in data["results"] if r["raceId"] == race["raceId"])
    t = TEMPLATES["T_driver_qualifying_race"]
    records = graph.run_records(t.graph_cypher, t.params({"race_id": race["raceId"], "driver_id": driver}))
    assert any("Result" in n.labels for record in records for n in record["nodes"])


def test_pit_extreme_graph_and_table_select_identical_stops_on_ties(graph):
    # 2019 Brazil has a tie at the fifth-fastest cutoff.
    t = TEMPLATES["T_race_pitstop_extremes"];params = t.params({"race_id": 1027})
    rows = graph.run(t.cypher, params)
    pairs = set()
    for record in graph.run_records(t.graph_cypher, params):
        d = next(n for n in record["nodes"] if "Driver" in n.labels)
        p = next(n for n in record["nodes"] if "PitStop" in n.labels)
        pairs.add((d["forename"] + " " + d["surname"], p["stop"]))
    assert pairs == {(r["Driver"], r["Stop_Number"]) for r in rows}


@pytest.mark.parametrize("team", [False, True])
def test_season_points_round_cutoff_matches_csv(graph, data, team):
    groups = defaultdict(list)
    for row in data["results"]:
        race = data["races_by_id"][row["raceId"]]
        if race["year"] == 2022 and race["round"] <= 10:
            groups[row["constructorId"] if team else row["driverId"]].append(row)
    expected = [(name(data, "constructors" if team else "drivers", k), sum(x["points"] for x in rs),
                 len({x["raceId"] for x in rs if x["position"] == 1})) for k, rs in groups.items()]
    expected.sort(key=lambda x: (-x[1], -x[2], x[0]))
    got = run(graph, "T_season_constructor_points" if team else "T_season_driver_points", year=2022, round=10)
    assert [(r["Constructor" if team else "Driver"], r["Grand_Prix_Points"], r["Wins"]) for r in got] == expected[:5]


@pytest.mark.parametrize("kind", ["driver", "team"])
def test_participant_counts_and_order_include_recorded_nonstarters(graph, data, kind):
    grouped = defaultdict(set)
    for row in data["results"]:
        if data["races_by_id"][row["raceId"]]["year"] == 1954:
            grouped[row["constructorId"] if kind == "team" else row["driverId"]].add(row["raceId"])
    expected = sorted([(name(data, "constructors" if kind == "team" else "drivers", k), len(rs))
                       for k, rs in grouped.items()], key=lambda x: (-x[1], x[0]))
    got = run(graph, "T_season_participants", year=1954, kind=kind)
    assert [(r["Name"], r["Races_Entered"]) for r in got] == expected[:120]
    assert all(r["Total_Participants"] == len(expected) for r in got)




def test_driver_profile_and_career_dates_are_source_values(graph, data):
    driver_id = 4;d = data["drivers_by_id"][driver_id]
    got = run(graph, "T_driver_profile", driver_id=driver_id)[0]
    assert (got["Driver"], got["Nationality"], got["Date_Of_Birth"], got["Code"]) == (
        name(data, "drivers", driver_id), d["nationality"], d["dob"], d["code"])
    races = {r["raceId"] for r in selected(data, {"driver_id": driver_id})}
    ordered = sorted((data["races_by_id"][key] for key in races), key=lambda r: r["date"])
    career = run(graph, "T_driver_career_span", driver_id=driver_id)[0]
    assert career["Race_Entries"] == len(races)
    assert (career["First_Race_Date"], career["Last_Race_Date"]) == (ordered[0]["date"], ordered[-1]["date"])


def test_driver_search_total_is_counted_before_display_limit(graph, data):
    rows = [d for d in data["drivers"] if d["nationality"] == "British"]
    rows.sort(key=lambda d: (d["surname"], d["forename"]))
    got = run(graph, "T_driver_search", nationality="British")
    assert [r["Driver"] for r in got] == [d["forename"] + " " + d["surname"] for d in rows[:40]]
    assert all(r["Total_Matching_Drivers"] == len(rows) for r in got)




def test_calendar_round_filter_keeps_full_season_count(graph, data):
    races = [r for r in data["races"] if r["year"] == 2022]
    race = next(r for r in races if r["round"] == 8)
    got = run(graph, "T_season_calendar", year=2022, round=8)[0]
    assert got["Race"] == race["name"] and got["Date"] == race["date"]
    assert got["Races_In_Season"] == len(races)


def test_team_changes_use_primary_team_and_lower_id_tiebreak(graph, data):
    per_year = {}
    for year in (2020,2021):
        counts = defaultdict(Counter)
        for r in data["results"]:
            if data["races_by_id"][r["raceId"]]["year"] == year:
                counts[r["driverId"]][r["constructorId"]] += 1
        per_year[year] = {d: min(cs, key=lambda c: (-cs[c],c)) for d,cs in counts.items()}
    expected = {name(data,"drivers",d): (name(data,"constructors",per_year[2020][d]),
                name(data,"constructors",per_year[2021][d])) for d in per_year[2020].keys() & per_year[2021].keys()
                if per_year[2020][d] != per_year[2021][d]}
    got = run(graph,"T_team_changes",year_from=2020,year_to=2021)
    assert {r["Driver"]:(r["Old_Team"],r["New_Team"]) for r in got} == expected
    assert all(r["Drivers_Changed"] == len(expected) for r in got)


def test_circuit_location_and_filtered_race_count(graph, data):
    circuit = next(c for c in data["circuits"] if c["circuitId"] == 14)
    races = [r for r in data["races"] if r["circuitId"] == 14 and 2010 <= r["year"] <= 2024]
    got = run(graph, "T_circuit_profile", circuit_id=14, year_from=2010, year_to=2024)[0]
    assert (got["Circuit"], got["Location"], got["Country"], got["Races_Held"]) == (
        circuit["name"], circuit["location"], circuit["country"], len(races))
    assert got["Latitude"] == float(circuit["lat"]) and got["Longitude"] == float(circuit["lng"])
    assert (got["First_Year"], got["Last_Year"]) == (min(r["year"] for r in races),max(r["year"] for r in races))


def test_constructor_identity_and_history(graph, data):
    got = run(graph,"T_constructor_profile",constructor_id=6)[0]
    rs = selected(data,{"constructor_id":6})
    years = [data["races_by_id"][r["raceId"]]["year"] for r in rs]
    assert got["Constructor"] == data["constructors_by_id"][6]["name"]
    assert got["Nationality"] == data["constructors_by_id"][6]["nationality"]
    assert (got["First_Season"],got["Last_Season"],got["Races_Entered"]) == (min(years),max(years),len({r["raceId"] for r in rs}))


def test_shared_team_comparison_does_not_multiply_points(graph, data):
    pairs = defaultdict(lambda: defaultdict(list))
    for r in selected(data,{"constructor_id":131,"year_from":2019,"year_to":2019}):
        if r["driverId"] in (1,822):pairs[r["raceId"]][r["driverId"]].append(r)
    shared = [p for p in pairs.values() if 1 in p and 822 in p]
    got = run(graph,"T_h2h_teammates",driver_id=1,driver2_id=822,constructor_id=131,year_from=2019,year_to=2019)[0]
    assert got["Shared_Races"] == len(shared)
    assert got["Driver_1_Ahead"] == sum(min(r["positionOrder"] for r in p[1]) < min(r["positionOrder"] for r in p[822]) for p in shared)
    assert got["Driver_2_Ahead"] == sum(min(r["positionOrder"] for r in p[822]) < min(r["positionOrder"] for r in p[1]) for p in shared)
    assert got["Driver_1_Points"] == sum(r["points"] for p in shared for r in p[1])
    assert got["Driver_2_Points"] == sum(r["points"] for p in shared for r in p[822])


def test_two_team_comparison_counts_each_shared_race_once(graph, data):
    pairs = defaultdict(lambda: defaultdict(list))
    for r in selected(data,{"year_from":2022,"year_to":2022}):
        if r["constructorId"] in (6,131):pairs[r["raceId"]][r["constructorId"]].append(r)
    shared = [p for p in pairs.values() if 6 in p and 131 in p]
    got = run(graph,"T_h2h_constructors",constructor_id=6,constructor2_id=131,year_from=2022,year_to=2022)[0]
    assert got["Shared_Races"] == len(shared)
    for number,team in ((1,6),(2,131)):
        assert got[f"Team_{number}_Points"] == sum(r["points"] for p in shared for r in p[team])
        assert got[f"Team_{number}_Podium_Finishes"] == sum(r["position"] is not None and r["position"] <= 3 for p in shared for r in p[team])


def test_race_finishing_rows_preserve_numeric_and_letter_positions(graph, data):
    race = next(r for r in data["races"] if r["year"] == 2019 and r["name"] == "German Grand Prix")
    expected = sorted((r for r in data["results"] if r["raceId"] == race["raceId"]),key=lambda r:r["positionOrder"])[:25]
    got = run(graph,"T_race_classification",race_id=race["raceId"],limit=25)
    assert [(r["Driver"],r["Position"],r["Grid"],r["Points"],r["Status"]) for r in got] == [
        (name(data,"drivers",r["driverId"]),r["positionText"],r["grid"],r["points"],data["status_by_id"][r["statusId"]]["status"]) for r in expected]


def test_qualifying_times_are_not_substituted_with_starting_grid(graph, data):
    race = next(r for r in data["races"] if r["year"] == 2023 and r["name"] == "Singapore Grand Prix")
    q = next(r for r in data["qualifying"] if r["raceId"] == race["raceId"] and r["driverId"] == 832)
    result = next(r for r in data["results"] if r["raceId"] == race["raceId"] and r["driverId"] == 832)
    got = run(graph,"T_driver_qualifying_race",race_id=race["raceId"],driver_id=832)[0]
    assert (got["Qualifying_Position"],got["Q1"],got["Q2"],got["Q3"],got["Starting_Grid"]) == (
        q["position"],q["q1"],q["q2"],q["q3"],result["grid"])


def test_no_rows_never_calls_the_language_model():
    from acl_ms3.pipeline import Pipeline, NO_DATA_REPLY
    from acl_ms3.understanding.gazetteer import Gazetteer
    from acl_ms3.understanding.intents import Decision
    from acl_ms3.understanding.session import Session
    class EmptyGraph:
        def run(self,*args):return []
        def run_records(self,*args):raise AssertionError("No rows should skip graph retrieval")
    def forbidden(*args):raise AssertionError("No rows must not invoke the language model")
    pipeline = Pipeline(graph=EmptyGraph(),gazetteer=Gazetteer.load(),chat=forbidden,write_log=lambda r:None,
                        classifier=lambda ex,cached:Decision('driver_performance',"classified","rules","isolate retrieval"))
    result = pipeline.handle("How many points did Leclerc score in 1900?",Session(),models=["groq:test"])
    assert result.status == "no_data" and result.reply == NO_DATA_REPLY and not result.answers
