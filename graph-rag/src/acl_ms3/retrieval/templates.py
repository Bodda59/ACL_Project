"""Parameterised Cypher templates. The LLM never writes Cypher; user text is never formatted in.

Every template returns named columns and ends with LIMIT. Optional filters use
`$x IS NULL OR ...`, so every parameter is always supplied.
"""
from dataclasses import dataclass, field

from acl_ms3.understanding.issues import GROUPS, FAMILIES, AMBIGUOUS, ISSUE_STATUSES

NOT_A_START = ["Did not qualify", "Did not prequalify", "Withdrew"]  # MS2 query 4 rule
GP_POINTS = "Points are Grand Prix points only: sprint points are not in the knowledge graph."


@dataclass(frozen=True)
class Template:
    id: str
    intent: str
    cypher: str
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    defaults: dict = field(default_factory=dict)
    scope: str = ""
    graph_cypher: str | None = None  # returns Neo4j elements for the subgraph view

    def params(self, slots: dict) -> dict:
        """Exactly the parameters this template declares; absent optional slots become null."""
        missing = [s for s in self.required if slots.get(s) is None]
        if missing:
            raise ValueError(f"{self.id} is missing {missing}")
        out = {s: slots[s] for s in self.required}
        for s in self.optional:
            value = slots.get(s)
            out[s] = self.defaults.get(s) if value is None else value
        for s, value in self.defaults.items():
            out.setdefault(s, value)
        return out


DRIVER_STATS = Template(
    id="T_driver_stats", intent="driver_performance",
    required=("driver_id",),
    optional=("year_from", "year_to", "circuit_id", "constructor_id"),
    defaults={"not_started": NOT_A_START},
    scope=GP_POINTS + " A start excludes 'Did not qualify', 'Did not prequalify' and 'Withdrew'."
          " Summed points are not official championship standings.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE ($year_from IS NULL OR s.year >= $year_from)
  AND ($year_to IS NULL OR s.year <= $year_to)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
  AND ($constructor_id IS NULL OR team.constructorId = $constructor_id)
RETURN d.forename + ' ' + d.surname AS Driver,
       count(DISTINCT race) AS Entries,
       count(DISTINCT CASE WHEN NOT st.status IN $not_started THEN race END) AS Starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN race END) AS Podiums,
       sum(res.points) AS Points,
       round(avg(res.positionOrder), 2) AS Average_Finishing_Order,
       min(res.position) AS Best_Finish,
       min(s.year) AS First_Season_Counted,
       max(s.year) AS Last_Season_Counted
LIMIT 1
""")

CONSTRUCTOR_STATS = Template(
    id="T_constructor_stats", intent="constructor_performance",
    required=("constructor_id",),
    optional=("year_from", "year_to", "circuit_id"),
    scope=GP_POINTS + " Summed points are not official standings (before 1979 only a team's best car"
          " scored). Classified means status 'Finished' or starting with '+'. Podiums count each car.",
    cypher="""
MATCH (team:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE ($year_from IS NULL OR s.year >= $year_from)
  AND ($year_to IS NULL OR s.year <= $year_to)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
WITH team, count(res) AS entries, count(DISTINCT race) AS races,
     count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS wins,
     count(CASE WHEN res.position <= 3 THEN 1 END) AS podiums,
     sum(res.points) AS points,
     count(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 END) AS classified,
     min(s.year) AS firstYear, max(s.year) AS lastYear
RETURN team.constructor_name AS Constructor, races AS Races, entries AS Car_Entries,
       wins AS Wins, podiums AS Podium_Finishes, points AS Points, classified AS Classified,
       round(toFloat(classified) / entries, 4) AS Classified_Finish_Rate,
       firstYear AS First_Season_Counted, lastYear AS Last_Season_Counted
LIMIT 1
""")

H2H_TEAMMATES = Template(
    id="T_h2h_teammates", intent="head_to_head",
    required=("driver_id", "driver2_id"),
    optional=("constructor_id", "year_from", "year_to"),
    scope="Only races where both drove for the same constructor. 'Ahead' compares positionOrder"
          " (best entry per race if a car was shared). " + GP_POINTS,
    cypher="""
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(a:Result)-[:FOR_RACE]->(race:Race),
      (d2:Driver {driverId: $driver2_id})<-[:BY_DRIVER]-(b:Result)-[:FOR_RACE]->(race),
      (a)-[:FOR_CONSTRUCTOR]->(team:Constructor)<-[:FOR_CONSTRUCTOR]-(b),
      (race)-[:IN_SEASON]->(s:Season)
WHERE ($constructor_id IS NULL OR team.constructorId = $constructor_id)
  AND ($year_from IS NULL OR s.year >= $year_from)
  AND ($year_to IS NULL OR s.year <= $year_to)
WITH d1, d2, team, race, s.year AS year, collect(DISTINCT a) AS aRows, collect(DISTINCT b) AS bRows
WITH d1, d2, team, race, year,
     reduce(m = 999, x IN aRows | CASE WHEN x.positionOrder < m THEN x.positionOrder ELSE m END) AS order1,
     reduce(m = 999, x IN bRows | CASE WHEN x.positionOrder < m THEN x.positionOrder ELSE m END) AS order2,
     reduce(p = 0.0, x IN aRows | p + x.points) AS points1,
     reduce(p = 0.0, x IN bRows | p + x.points) AS points2,
     size([x IN aRows WHERE x.position = 1]) > 0 AS win1,
     size([x IN bRows WHERE x.position = 1]) > 0 AS win2,
     size([x IN aRows WHERE x.position <= 3]) > 0 AS podium1,
     size([x IN bRows WHERE x.position <= 3]) > 0 AS podium2
RETURN team.constructor_name AS Constructor,
       d1.forename + ' ' + d1.surname AS Driver_1,
       d2.forename + ' ' + d2.surname AS Driver_2,
       count(race) AS Shared_Races,
       count(CASE WHEN order1 < order2 THEN 1 END) AS Driver_1_Ahead,
       count(CASE WHEN order2 < order1 THEN 1 END) AS Driver_2_Ahead,
       sum(points1) AS Driver_1_Points, sum(points2) AS Driver_2_Points,
       count(CASE WHEN win1 THEN 1 END) AS Driver_1_Wins,
       count(CASE WHEN win2 THEN 1 END) AS Driver_2_Wins,
       count(CASE WHEN podium1 THEN 1 END) AS Driver_1_Podiums,
       count(CASE WHEN podium2 THEN 1 END) AS Driver_2_Podiums,
       min(year) AS First_Season, max(year) AS Last_Season
ORDER BY Shared_Races DESC, Constructor
LIMIT 10
""")

RACE_CLASSIFICATION = Template(
    id="T_race_classification", intent="race_circuit_facts",
    required=("race_id",), optional=("limit",), defaults={"limit": 10},
    scope="Grand Prix classification in finishing order, limited to the top rows shown. " + GP_POINTS,
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor),
      (res)-[:HAS_STATUS]->(st:Status)
RETURN race.name AS Race, race.year AS Year, toString(race.date) AS Date,
       res.positionOrder AS Finishing_Order, res.positionText AS Position,
       d.forename + ' ' + d.surname AS Driver, team.constructor_name AS Constructor,
       res.grid AS Grid, res.points AS Points, st.status AS Status
ORDER BY res.positionOrder
LIMIT $limit
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(res:Result)-[b:BY_DRIVER]->(d:Driver),
      (res)-[fc:FOR_CONSTRUCTOR]->(team:Constructor)
WITH race, f, res, b, d, fc, team
ORDER BY res.positionOrder
LIMIT $limit
RETURN [race, res, d, team] AS nodes, [f, b, fc] AS rels
LIMIT $limit
""")

CIRCUIT_PROFILE = Template(
    id="T_circuit_profile", intent="race_circuit_facts",
    required=("circuit_id",), optional=("year_from", "year_to"),
    scope="Race counts cover the Grands Prix in the knowledge graph, within the years asked for.",
    cypher="""
MATCH (c:Circuit {circuitId: $circuit_id})
OPTIONAL MATCH (c)<-[:AT_CIRCUIT]-(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
RETURN c.circuit_name AS Circuit, c.circuit_loc AS Location, c.circuit_country AS Country,
       c.lat AS Latitude, c.lng AS Longitude, c.alt AS Altitude_m,
       count(race) AS Races_Held, min(race.year) AS First_Year, max(race.year) AS Last_Year
LIMIT 1
""")

RACE_GRID_GAINS = Template(
    id="T_race_grid_gains", intent="qualifying_grid",
    required=("race_id",), optional=("driver_id",),
    scope="Places gained = grid slot minus finishing order. Excludes grid 0 (no numbered slot,"
          " e.g. pit-lane start) and drivers without an official finishing position.",
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE res.grid > 0 AND res.position IS NOT NULL
  AND ($driver_id IS NOT NULL OR res.grid > res.positionOrder)
  AND ($driver_id IS NULL OR d.driverId = $driver_id)
RETURN race.name AS Race, race.year AS Year, d.forename + ' ' + d.surname AS Driver,
       team.constructor_name AS Constructor, res.grid AS Grid,
       res.positionOrder AS Finish, res.grid - res.positionOrder AS Places_Gained
ORDER BY Places_Gained DESC, Finish
LIMIT 5
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(res:Result)-[b:BY_DRIVER]->(d:Driver),
      (res)-[fc:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE res.grid > 0 AND res.position IS NOT NULL
  AND ($driver_id IS NOT NULL OR res.grid > res.positionOrder)
  AND ($driver_id IS NULL OR d.driverId = $driver_id)
WITH race, f, res, b, d, fc, team
ORDER BY res.grid - res.positionOrder DESC, res.positionOrder
LIMIT 5
RETURN [race, res, d, team] AS nodes, [f, b, fc] AS rels
LIMIT 5
""")

PITSTOP_EXTREMES = Template(
    id="T_race_pitstop_extremes", intent="pit_stops",
    required=("race_id",), optional=("slowest",), defaults={"slowest": False},
    scope="Pit-stop data starts in 2011. Duration is pit-lane time, not only stationary time."
          " Stops are ordered by milliseconds.",
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
RETURN race.name AS Race, race.year AS Year, d.forename + ' ' + d.surname AS Driver,
       p.stop AS Stop_Number, p.lap AS Lap, p.duration AS Duration,
       p.milliseconds AS Milliseconds
ORDER BY CASE WHEN $slowest THEN -p.milliseconds ELSE p.milliseconds END, Driver, Stop_Number
LIMIT 5
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(p:PitStop)-[b:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
WITH race, f, p, b, d
ORDER BY CASE WHEN $slowest THEN -p.milliseconds ELSE p.milliseconds END,
         d.forename + ' ' + d.surname, p.stop
LIMIT 5
RETURN [race, p, d] AS nodes, [f, b] AS rels
LIMIT 5
""")

SEASON_DRIVER_POINTS = Template(
    id="T_season_driver_points", intent="season_overview",
    required=("year",), optional=("round", "limit"), defaults={"limit": 5},
    scope=GP_POINTS + " With a round number, points are summed up to that round. These are summed"
          " race points, not official championship standings (before 1991 only a driver's best"
          " results counted).",
    cypher="""
MATCH (:Season {year: $year})<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE $round IS NULL OR race.round <= $round
WITH d, sum(res.points) AS points,
     count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS wins
RETURN $year AS Season, d.forename + ' ' + d.surname AS Driver, points AS Grand_Prix_Points, wins AS Wins
ORDER BY Grand_Prix_Points DESC, Wins DESC, Driver
LIMIT $limit
""")

DRIVER_PROFILE = Template(
    id="T_driver_profile", intent="driver_performance",
    required=("driver_id",),
    scope="Code and permanent number are not recorded for many older drivers.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})
RETURN d.forename + ' ' + d.surname AS Driver, d.forename AS Forename, d.surname AS Surname,
       d.nationality AS Nationality, toString(d.dob) AS Date_Of_Birth,
       d.code AS Code, d.number AS Permanent_Number
LIMIT 1
""")

CONSTRUCTOR_PROFILE = Template(
    id="T_constructor_profile", intent="constructor_performance",
    required=("constructor_id",),
    scope="Renamed teams are separate constructors in this data.",
    cypher="""
MATCH (team:Constructor {constructorId: $constructor_id})
OPTIONAL MATCH (team)<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(race:Race)
RETURN team.constructor_name AS Constructor, team.constructor_nationality AS Nationality,
       min(race.year) AS First_Season, max(race.year) AS Last_Season,
       count(DISTINCT race) AS Races_Entered
LIMIT 1
""")

RANK_DRIVERS = Template(
    id="T_rank_drivers", intent="driver_performance",
    required=("metric",),
    optional=("year_from", "year_to", "circuit_id", "nationality", "limit"),
    defaults={"limit": 5, "not_started": NOT_A_START},
    scope="Poles mean starting from grid position 1. " + GP_POINTS +
          " Fastest-lap data starts in 2004.",
    cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
  AND ($nationality IS NULL OR d.nationality = $nationality)
WITH d,
     count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS wins,
     count(DISTINCT CASE WHEN res.position <= 3 THEN race END) AS podiums,
     count(DISTINCT CASE WHEN res.grid = 1 THEN race END) AS poles,
     sum(res.points) AS points,
     count(DISTINCT CASE WHEN NOT st.status IN $not_started THEN race END) AS starts,
     count(DISTINCT CASE WHEN res.rank = 1 THEN race END) AS fastestLaps
WITH d, CASE $metric
          WHEN 'wins' THEN wins WHEN 'podiums' THEN podiums WHEN 'poles' THEN poles
          WHEN 'points' THEN points WHEN 'starts' THEN starts
          WHEN 'fastest_laps' THEN fastestLaps END AS value
WHERE value > 0
RETURN d.forename + ' ' + d.surname AS Driver, $metric AS Metric, value AS Value
ORDER BY Value DESC, Driver
LIMIT $limit
""")


# ----------------------------------------------------------------------------------------
# Widened set. A list query returns a Total_... column counted by the database before
# LIMIT, so the language model never has to count rows.
# ----------------------------------------------------------------------------------------

# Optional filters shared by the driver and constructor result queries.
_RESULT_FILTERS = """($year_from IS NULL OR s.year >= $year_from)
  AND ($year_to IS NULL OR s.year <= $year_to)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)"""

_DRIVER_ROWS = """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE """ + _RESULT_FILTERS + """
  AND ($constructor_id IS NULL OR team.constructorId = $constructor_id)
"""

_CONSTRUCTOR_ROWS = """
MATCH (team:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status),
      (res)-[:BY_DRIVER]->(d:Driver),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE """ + _RESULT_FILTERS + """
"""

_DRIVER_FILTERS = ("year_from", "year_to", "circuit_id", "constructor_id")
_TEAM_FILTERS = ("year_from", "year_to", "circuit_id")

# ------------------------------------------------------------------ driver_stats

DRIVER_RESULTS = Template(
    id="T_driver_results_list", intent="driver_performance",
    required=("driver_id",), optional=_DRIVER_FILTERS + ("limit",), defaults={"limit": 30},
    scope="One row per race entry in date order, limited to the rows shown. " + GP_POINTS,
    cypher=_DRIVER_ROWS + """
WITH d, res, race, team, st
ORDER BY race.date
WITH d, collect({year: race.year, race: race.name, team: team.constructor_name, grid: res.grid,
                 position: res.positionText, points: res.points, status: st.status}) AS items
UNWIND items AS i
RETURN d.forename + ' ' + d.surname AS Driver, i.year AS Year, i.race AS Race, i.team AS Constructor,
       i.grid AS Grid, i.position AS Position, i.points AS Points, i.status AS Status,
       size(items) AS Total_Entries
LIMIT $limit
""")

DRIVER_BY_SEASON = Template(
    id="T_driver_points_by_season", intent="driver_performance",
    required=("driver_id",), optional=_DRIVER_FILTERS,
    scope=GP_POINTS + " Summed points are not official championship standings.",
    cypher=_DRIVER_ROWS + """
RETURN d.forename + ' ' + d.surname AS Driver, s.year AS Year, count(DISTINCT race) AS Races,
       sum(res.points) AS Grand_Prix_Points,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN race END) AS Podiums
ORDER BY Year
LIMIT 75
""")

# ------------------------------------------------------------------ constructor_stats

CONSTRUCTOR_SPLIT = Template(
    id="T_constructor_points_split", intent="constructor_performance",
    required=("constructor_id",), optional=_TEAM_FILTERS,
    scope=GP_POINTS + " Points are those scored in this team's cars.",
    cypher=_CONSTRUCTOR_ROWS + """
WITH team, d, sum(res.points) AS points, count(DISTINCT race) AS races
ORDER BY points DESC, races DESC, d.surname
WITH team, collect({driver: d.forename + ' ' + d.surname, points: points, races: races}) AS items
WITH team, items, reduce(t = 0.0, i IN items | t + i.points) AS teamPoints
UNWIND items AS i
RETURN team.constructor_name AS Constructor, i.driver AS Driver, i.points AS Grand_Prix_Points,
       i.races AS Races, teamPoints AS Team_Total_Points, size(items) AS Total_Drivers
LIMIT 30
""")

CONSTRUCTOR_BY_SEASON = Template(
    id="T_constructor_points_by_season", intent="constructor_performance",
    required=("constructor_id",), optional=_TEAM_FILTERS,
    scope=GP_POINTS + " Summed points are not official standings.",
    cypher=_CONSTRUCTOR_ROWS + """
RETURN team.constructor_name AS Constructor, s.year AS Year, count(DISTINCT race) AS Races,
       sum(res.points) AS Grand_Prix_Points,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       count(CASE WHEN res.position <= 3 THEN 1 END) AS Podium_Finishes
ORDER BY Year
LIMIT 75
""")

# ------------------------------------------------------------------ head_to_head

H2H_TOTALS = Template(
    id="T_h2h_drivers_totals", intent="head_to_head",
    required=("driver_id", "driver2_id"), optional=("year_from", "year_to", "circuit_id"),
    scope="Each driver's own totals; the two did not necessarily share a team or a race. " + GP_POINTS,
    cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE d.driverId IN [$driver_id, $driver2_id]
  AND """ + _RESULT_FILTERS + """
RETURN d.forename + ' ' + d.surname AS Driver, count(DISTINCT race) AS Races,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN race END) AS Podiums,
       sum(res.points) AS Grand_Prix_Points,
       round(avg(res.positionOrder), 2) AS Average_Finishing_Order,
       min(res.position) AS Best_Finish,
       min(s.year) AS First_Season_Counted, max(s.year) AS Last_Season_Counted
ORDER BY Driver
LIMIT 2
""")

H2H_GRID = Template(
    id="T_h2h_drivers_grid", intent="head_to_head",
    required=("driver_id", "driver2_id"),
    optional=("constructor_id", "year_from", "year_to", "circuit_id"),
    scope="Races both entered where both had a numbered grid slot. This compares starting grid,"
          " which can differ from qualifying order because of penalties.",
    cypher="""
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(a:Result)-[:FOR_RACE]->(race:Race),
      (d2:Driver {driverId: $driver2_id})<-[:BY_DRIVER]-(b:Result)-[:FOR_RACE]->(race),
      (a)-[:FOR_CONSTRUCTOR]->(teamA:Constructor),
      (b)-[:FOR_CONSTRUCTOR]->(teamB:Constructor),
      (race)-[:IN_SEASON]->(s:Season),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE a.grid > 0 AND b.grid > 0
  AND ($constructor_id IS NULL OR (teamA.constructorId = $constructor_id AND teamB.constructorId = $constructor_id))
  AND """ + _RESULT_FILTERS + """
WITH d1, d2, race, s.year AS year, min(a.grid) AS grid1, min(b.grid) AS grid2
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       count(race) AS Shared_Races,
       count(CASE WHEN grid1 < grid2 THEN 1 END) AS Driver_1_Started_Ahead,
       count(CASE WHEN grid2 < grid1 THEN 1 END) AS Driver_2_Started_Ahead,
       min(year) AS First_Season, max(year) AS Last_Season
LIMIT 1
""")

H2H_CONSTRUCTORS = Template(
    id="T_h2h_constructors", intent="head_to_head",
    required=("constructor_id", "constructor2_id"),
    optional=("year_from", "year_to", "circuit_id"),
    scope="Only races both teams entered. 'Best car ahead' compares each team's best-placed car."
          " Podium finishes count each car. " + GP_POINTS,
    cypher="""
MATCH (t1:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(a:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE """ + _RESULT_FILTERS + """
WITH t1, race, s.year AS year, collect(a) AS cars1
MATCH (t2:Constructor {constructorId: $constructor2_id})<-[:FOR_CONSTRUCTOR]-(b:Result)-[:FOR_RACE]->(race)
WITH t1, t2, race, year, cars1, collect(b) AS cars2
WITH t1, t2, year,
     reduce(m = 999, x IN cars1 | CASE WHEN x.positionOrder < m THEN x.positionOrder ELSE m END) AS best1,
     reduce(m = 999, x IN cars2 | CASE WHEN x.positionOrder < m THEN x.positionOrder ELSE m END) AS best2,
     reduce(p = 0.0, x IN cars1 | p + x.points) AS points1,
     reduce(p = 0.0, x IN cars2 | p + x.points) AS points2,
     size([x IN cars1 WHERE x.position <= 3]) AS podiums1,
     size([x IN cars2 WHERE x.position <= 3]) AS podiums2
RETURN t1.constructor_name AS Team_1, t2.constructor_name AS Team_2, count(*) AS Shared_Races,
       count(CASE WHEN best1 < best2 THEN 1 END) AS Team_1_Best_Car_Ahead,
       count(CASE WHEN best2 < best1 THEN 1 END) AS Team_2_Best_Car_Ahead,
       sum(points1) AS Team_1_Points, sum(points2) AS Team_2_Points,
       count(CASE WHEN best1 = 1 THEN 1 END) AS Team_1_Wins,
       count(CASE WHEN best2 = 1 THEN 1 END) AS Team_2_Wins,
       sum(podiums1) AS Team_1_Podium_Finishes, sum(podiums2) AS Team_2_Podium_Finishes,
       min(year) AS First_Season, max(year) AS Last_Season
LIMIT 1
""")

# ------------------------------------------------------------------ race_result

RACE_DRIVER_RESULT = Template(
    id="T_race_driver_result", intent="race_circuit_facts",
    required=("race_id", "driver_id"), scope="One driver's record in one Grand Prix. " + GP_POINTS,
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor),
      (res)-[:HAS_STATUS]->(st:Status)
RETURN race.name AS Race, race.year AS Year, d.forename + ' ' + d.surname AS Driver,
       team.constructor_name AS Constructor, res.grid AS Grid, res.positionText AS Position,
       res.positionOrder AS Finishing_Order, res.points AS Points, res.laps AS Laps,
       res.time AS Time_Or_Gap, st.status AS Status
ORDER BY Finishing_Order
LIMIT 5
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(res:Result)-[b:BY_DRIVER]->(d:Driver {driverId: $driver_id}),
      (res)-[fc:FOR_CONSTRUCTOR]->(team:Constructor),
      (res)-[hs:HAS_STATUS]->(st:Status)
RETURN [race, res, d, team, st] AS nodes, [f, b, fc, hs] AS rels
LIMIT 5
""")

RACE_TEAM_RESULT = Template(
    id="T_race_team_result", intent="race_circuit_facts",
    required=("race_id", "constructor_id"), scope="One team's cars in one Grand Prix. " + GP_POINTS,
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:FOR_CONSTRUCTOR]->(team:Constructor {constructorId: $constructor_id}),
      (res)-[:BY_DRIVER]->(d:Driver),
      (res)-[:HAS_STATUS]->(st:Status)
RETURN race.name AS Race, race.year AS Year, team.constructor_name AS Constructor,
       d.forename + ' ' + d.surname AS Driver, res.grid AS Grid, res.positionText AS Position,
       res.positionOrder AS Finishing_Order, res.points AS Points, st.status AS Status
ORDER BY Finishing_Order
LIMIT 20
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(res:Result)-[fc:FOR_CONSTRUCTOR]->(team:Constructor {constructorId: $constructor_id}),
      (res)-[b:BY_DRIVER]->(d:Driver)
RETURN [race, res, d, team] AS nodes, [f, b, fc] AS rels
LIMIT 20
""")

RACE_FASTEST_LAP = Template(
    id="T_race_fastest_lap", intent="race_circuit_facts",
    required=("race_id",), scope="Fastest-lap data starts in 2004.",
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE res.rank = 1
RETURN race.name AS Race, race.year AS Year, d.forename + ' ' + d.surname AS Driver,
       team.constructor_name AS Constructor, res.fastestLapTime AS Lap_Time,
       res.fastestLap AS Lap_Number, res.fastestLapSpeed AS Speed_Kph
LIMIT 3
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(res:Result)-[b:BY_DRIVER]->(d:Driver),
      (res)-[fc:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE res.rank = 1
RETURN [race, res, d, team] AS nodes, [f, b, fc] AS rels
LIMIT 3
""")

RACE_DETAILS = Template(
    id="T_race_details", intent="race_circuit_facts",
    required=("race_id",), scope="Start time is not recorded for many older races.",
    cypher="""
MATCH (race:Race {raceId: $race_id})-[:AT_CIRCUIT]->(c:Circuit)
RETURN race.name AS Race, race.year AS Year, race.round AS Round, toString(race.date) AS Date,
       race.time AS Start_Time_UTC, c.circuit_name AS Circuit, c.circuit_loc AS Location,
       c.circuit_country AS Country
LIMIT 1
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})-[at:AT_CIRCUIT]->(c:Circuit),
      (race)-[ins:IN_SEASON]->(s:Season)
RETURN [race, c, s] AS nodes, [at, ins] AS rels
LIMIT 1
""")

# ------------------------------------------------------------------ circuit_info

CIRCUIT_WINNERS = Template(
    id="T_circuit_winners", intent="race_circuit_facts",
    required=("circuit_id",), optional=("year_from", "year_to"),
    scope="Grand Prix winners at this circuit, most recent first, limited to the rows shown.",
    cypher="""
MATCH (c:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE res.position = 1
  AND ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH c, race, res, d, team
ORDER BY race.date DESC, d.surname, d.forename, res.resultId
WITH c, collect({year: race.year, race: race.name, driver: d.forename + ' ' + d.surname,
                 team: team.constructor_name, id: race.raceId}) AS items
UNWIND items AS i
RETURN c.circuit_name AS Circuit, i.year AS Year, i.race AS Race, i.driver AS Winner,
       i.team AS Constructor,
       size(reduce(seen = [], x IN items | CASE WHEN x.id IN seen THEN seen ELSE seen + x.id END)) AS Total_Races
LIMIT 30
""",
    graph_cypher="""
MATCH (c:Circuit {circuitId: $circuit_id})<-[at:AT_CIRCUIT]-(race:Race)<-[f:FOR_RACE]-(res:Result)-[b:BY_DRIVER]->(d:Driver),
      (res)-[fc:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE res.position = 1
  AND ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH c, at, race, f, res, b, d, fc, team
ORDER BY race.date DESC, d.surname, d.forename, res.resultId
LIMIT 30
RETURN [c, race, res, d, team] AS nodes, [at, f, b, fc] AS rels
LIMIT 30
""")

CIRCUIT_SEARCH = Template(
    id="T_circuit_search", intent="race_circuit_facts",
    required=("country",), scope="Circuits recorded in the knowledge graph.",
    cypher="""
MATCH (c:Circuit {circuit_country: $country})
OPTIONAL MATCH (c)<-[:AT_CIRCUIT]-(race:Race)
WITH c, count(race) AS races
ORDER BY races DESC, c.circuit_name
WITH collect({name: c.circuit_name, location: c.circuit_loc, races: races}) AS items
UNWIND items AS i
RETURN $country AS Country, i.name AS Circuit, i.location AS Location, i.races AS Races_Held,
       size(items) AS Total_Circuits
LIMIT 40
""")

# ------------------------------------------------------------------ qualifying_grid

QUALIFYING_SCOPE = (
    "Qualifying position is the recorded ranking in qualifying; Starting_Grid is the recorded "
    "numbered position for the race start. Show both when available. They can differ because "
    "of penalties, other starting-order adjustments, or historical weekend formats. "
    "A difference alone does not identify a penalty, its size, or its recipient. "
    "Qualifying coverage is incomplete, especially in older years. A missing qualifying "
    "position means it is unavailable in this dataset, not that qualifying did not happen "
    "or that the driver failed to qualify. Only an explicit recorded status can establish "
    "'Did not qualify' or 'Did not prequalify'. A recorded grid number alone does not prove "
    "the driver started: do not describe entries marked 'Did not qualify', 'Did not prequalify' "
    "or 'Withdrew' as race starts. A missing Q1/Q2/Q3 time does not establish "
    "the reason: the driver may not have reached that part, may have set no time, the part "
    "may not apply to that era's format, or the data may be incomplete. "
    "A null Starting_Grid means no positive numbered slot is recorded; do not infer a pit-lane start."
)

# The table and graph must select the same capped rows, including grid fallback.
_RACE_QUALIFYING_ROWS = """
MATCH (race:Race {raceId: $race_id})
OPTIONAL MATCH (race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(qd:Driver),
               (q)-[:FOR_CONSTRUCTOR]->(qt:Constructor)
OPTIONAL MATCH (qd)<-[:BY_DRIVER]-(started:Result)-[:FOR_RACE]->(race)
OPTIONAL MATCH (started)-[:HAS_STATUS]->(startStatus:Status)
WITH race, q, qd, qt, min(CASE WHEN started.grid > 0 THEN started.grid END) AS grid,
     collect(DISTINCT startStatus.status) AS statuses
WITH race, collect(CASE WHEN q IS NOT NULL THEN
       {pos: q.position, driver: qd.forename + ' ' + qd.surname, team: qt.constructor_name,
        grid: grid, q1: q.q1, q2: q.q2, q3: q.q3, statuses: statuses, fact: q,
        source: 'qualifying data'} END) AS quali
OPTIONAL MATCH (race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(gd:Driver),
               (res)-[:FOR_CONSTRUCTOR]->(gt:Constructor)
WHERE NOT EXISTS { MATCH (gd)<-[:BY_DRIVER]-(:Qualifying)-[:FOR_RACE]->(race) }
OPTIONAL MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH race, quali, collect(CASE WHEN res IS NOT NULL THEN
       {pos: null, driver: gd.forename + ' ' + gd.surname, team: gt.constructor_name,
        grid: CASE WHEN res.grid > 0 THEN res.grid END,
        statuses: CASE WHEN st IS NULL THEN [] ELSE [st.status] END, fact: res,
        source: 'qualifying record unavailable in this dataset'} END) AS fromGrid
UNWIND quali + fromGrid AS i
WITH race, i ORDER BY coalesce(i.pos, i.grid, 999999), i.driver, i.fact.number
LIMIT $limit
"""

RACE_QUALIFYING = Template(
    id="T_race_qualifying", intent="qualifying_grid",
    required=("race_id",), optional=("limit",), defaults={"limit": 10},
    scope=QUALIFYING_SCOPE,
    cypher=_RACE_QUALIFYING_ROWS + """
RETURN race.name AS Race, race.year AS Year, i.pos AS Qualifying_Position, i.driver AS Driver,
       i.team AS Constructor, i.grid AS Starting_Grid, i.q1 AS Q1, i.q2 AS Q2, i.q3 AS Q3,
       i.statuses AS Recorded_Result_Status, i.source AS Source
LIMIT $limit
""",
    graph_cypher=_RACE_QUALIFYING_ROWS + """
WITH race, i.fact AS fact
MATCH (fact)-[f:FOR_RACE]->(race), (fact)-[b:BY_DRIVER]->(d:Driver),
      (fact)-[fc:FOR_CONSTRUCTOR]->(team:Constructor)
RETURN [race, fact, d, team] AS nodes, [f, b, fc] AS rels
LIMIT $limit
""")

DRIVER_QUALIFYING_RACE = Template(
    id="T_driver_qualifying_race", intent="qualifying_grid",
    required=("race_id", "driver_id"),
    scope=QUALIFYING_SCOPE,
    cypher="""
MATCH (race:Race {raceId: $race_id}), (d:Driver {driverId: $driver_id})
OPTIONAL MATCH (race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d)
OPTIONAL MATCH (race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d)
OPTIONAL MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH race, d, q, min(CASE WHEN res.grid > 0 THEN res.grid END) AS grid,
     count(res) AS resultCount, collect(DISTINCT st.status) AS resultStatuses
WHERE q IS NOT NULL OR resultCount > 0
RETURN race.name AS Race, race.year AS Year, d.forename + ' ' + d.surname AS Driver,
       q.position AS Qualifying_Position, q.q1 AS Q1, q.q2 AS Q2, q.q3 AS Q3, grid AS Starting_Grid,
       resultStatuses AS Recorded_Result_Status,
       CASE WHEN q IS NULL THEN 'qualifying record unavailable in this dataset' ELSE 'qualifying data' END AS Source
LIMIT 1
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(fact)-[b:BY_DRIVER]->(d:Driver {driverId: $driver_id}),
      (fact)-[fc:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE fact:Qualifying OR fact:Result
RETURN [race, fact, d, team] AS nodes, [f, b, fc] AS rels
LIMIT 10
""")

DRIVER_POLES = Template(
    id="T_driver_poles", intent="qualifying_grid",
    required=("driver_id",), optional=_DRIVER_FILTERS,
    scope="A pole here means starting from grid position 1 (all eras), which can differ from"
          " finishing first in qualifying when penalties apply. Average grid excludes grid 0"
          " (no numbered slot, e.g. a pit-lane start).",
    cypher=_DRIVER_ROWS + """
RETURN d.forename + ' ' + d.surname AS Driver, count(DISTINCT race) AS Race_Entries,
       count(DISTINCT CASE WHEN res.grid = 1 THEN race END) AS Poles,
       count(DISTINCT CASE WHEN res.grid IN [1, 2] THEN race END) AS Front_Row_Starts,
       round(avg(CASE WHEN res.grid > 0 THEN res.grid END), 2) AS Average_Grid,
       count(DISTINCT CASE WHEN res.grid = 0 THEN race END) AS Starts_Without_Grid_Slot,
       min(s.year) AS First_Season_Counted, max(s.year) AS Last_Season_Counted
LIMIT 1
""")

DRIVER_Q3 = Template(
    id="T_driver_q3", intent="qualifying_grid",
    required=("driver_id",), optional=("year_from", "year_to", "circuit_id"),
    scope="Counts qualifying records with a Q3 time, from 2006 (the three-part format). A driver"
          " who reached Q3 without setting a time is not counted.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE s.year >= 2006
  AND """ + _RESULT_FILTERS + """
RETURN d.forename + ' ' + d.surname AS Driver, count(q) AS Qualifying_Records,
       count(q.q2) AS Records_With_Q2_Time, count(q.q3) AS Records_With_Q3_Time,
       min(s.year) AS First_Season_Counted, max(s.year) AS Last_Season_Counted
LIMIT 1
""")

# ------------------------------------------------------------------ pit_stops

_PIT_SCOPE = "Pit-stop data starts in 2011. Duration is pit-lane time, not only stationary time."

RACE_PITSTOPS = Template(
    id="T_race_pitstops", intent="pit_stops",
    required=("race_id",),
    scope=_PIT_SCOPE + " Lists drivers who made at least one stop.",
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WITH race, d, count(p) AS stops, min(p.lap) AS firstLap
ORDER BY firstLap, d.surname
WITH race, collect({driver: d.forename + ' ' + d.surname, stops: stops, firstLap: firstLap}) AS items
WITH race, items, reduce(t = 0, i IN items | t + i.stops) AS total
UNWIND items AS i
RETURN race.name AS Race, race.year AS Year, i.driver AS Driver, i.stops AS Stops,
       i.firstLap AS First_Stop_Lap, total AS Total_Stops_In_Race, size(items) AS Drivers_Who_Stopped
LIMIT 30
""")

RACE_PITSTOP_AVERAGE = Template(
    id="T_race_pitstop_average", intent="pit_stops",
    required=("race_id",),
    scope="Average stops per classified finisher (status 'Finished' or starting with '+'),"
          " counting classified finishers who made no stop. Stops by other drivers are excluded."
          " Only races with pit-stop data (2011 onwards).",
    cypher="""
MATCH (race:Race {raceId: $race_id})
WHERE EXISTS { MATCH (:PitStop)-[:FOR_RACE]->(race) }
MATCH (race)<-[:FOR_RACE]-(res:Result)-[:HAS_STATUS]->(st:Status),
      (res)-[:BY_DRIVER]->(d:Driver)
WHERE st.status = 'Finished' OR st.status STARTS WITH '+'
OPTIONAL MATCH (race)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d)
WITH race, d, count(DISTINCT p) AS stops
RETURN race.name AS Race, race.year AS Year, count(d) AS Classified_Finishers,
       sum(stops) AS Stops_By_Classified_Finishers,
       round(toFloat(sum(stops)) / count(d), 2) AS Average_Stops_Per_Classified_Finisher,
       count(CASE WHEN stops = 0 THEN 1 END) AS Finishers_With_No_Stop
LIMIT 1
""")

DRIVER_PITSTOPS_RACE = Template(
    id="T_driver_pitstops_race", intent="pit_stops",
    required=("race_id", "driver_id"), scope=_PIT_SCOPE,
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
WITH race, d, p
ORDER BY p.stop
WITH race, d, collect(p) AS stops
UNWIND stops AS p
RETURN race.name AS Race, race.year AS Year, d.forename + ' ' + d.surname AS Driver,
       p.stop AS Stop_Number, p.lap AS Lap, p.duration AS Duration, p.milliseconds AS Milliseconds,
       size(stops) AS Total_Stops
LIMIT 20
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(p:PitStop)-[b:BY_DRIVER]->(d:Driver {driverId: $driver_id})
RETURN [race, p, d] AS nodes, [f, b] AS rels
LIMIT 20
""")

DRIVER_PITSTOPS_SEASON = Template(
    id="T_driver_pitstops_season", intent="pit_stops",
    required=("driver_id", "year"),
    scope=_PIT_SCOPE + " The average includes very long stops, for example during race suspensions.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(:Season {year: $year})
RETURN d.forename + ' ' + d.surname AS Driver, $year AS Season, count(p) AS Total_Stops,
       count(DISTINCT race) AS Races_With_A_Stop,
       round(avg(p.milliseconds)) AS Average_Milliseconds, min(p.milliseconds) AS Fastest_Milliseconds
ORDER BY Driver
LIMIT 1
""")

TEAM_PITSTOPS_RACE = Template(
    id="T_team_pitstops_race", intent="pit_stops",
    required=("race_id", "constructor_id"),
    scope=_PIT_SCOPE + " The team is taken from each driver's result in this race.",
    cypher="""
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor {constructorId: $constructor_id})
WITH DISTINCT race, team, d, p
ORDER BY p.lap, d.surname, p.stop
WITH race, team, collect({driver: d.forename + ' ' + d.surname, stop: p.stop, lap: p.lap,
                          duration: p.duration, ms: p.milliseconds}) AS items
UNWIND items AS i
RETURN race.name AS Race, race.year AS Year, team.constructor_name AS Constructor,
       i.driver AS Driver, i.stop AS Stop_Number, i.lap AS Lap, i.duration AS Duration,
       i.ms AS Milliseconds, size(items) AS Total_Team_Stops
LIMIT 20
""",
    graph_cypher="""
MATCH (race:Race {raceId: $race_id})<-[f:FOR_RACE]-(p:PitStop)-[b:BY_DRIVER]->(d:Driver)<-[rb:BY_DRIVER]-(res:Result)-[rf:FOR_RACE]->(race),
      (res)-[fc:FOR_CONSTRUCTOR]->(team:Constructor {constructorId: $constructor_id})
RETURN [race, p, d, res, team] AS nodes, [f, b, rb, rf, fc] AS rels
LIMIT 20
""")

# ------------------------------------------------------------------ season_overview

SEASON_CALENDAR = Template(
    id="T_season_calendar", intent="season_overview",
    required=("year",), optional=("round",), scope="Grands Prix recorded for the season.",
    cypher="""
MATCH (:Season {year: $year})<-[:IN_SEASON]-(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
WITH race, c
ORDER BY race.round
WITH collect({round: race.round, race: race.name, date: toString(race.date),
              circuit: c.circuit_name}) AS items
UNWIND items AS i
WITH i, size(items) AS total
WHERE $round IS NULL OR i.round = $round
RETURN $year AS Season, i.round AS Round, i.race AS Race, i.date AS Date, i.circuit AS Circuit,
       total AS Races_In_Season
ORDER BY Round
LIMIT 30
""",
    graph_cypher="""
MATCH (s:Season {year: $year})<-[ins:IN_SEASON]-(race:Race)-[at:AT_CIRCUIT]->(c:Circuit)
WHERE $round IS NULL OR race.round = $round
WITH s, ins, race, at, c
ORDER BY race.round
LIMIT 30
RETURN [s, race, c] AS nodes, [ins, at] AS rels
LIMIT 30
""")

SEASON_CONSTRUCTOR_POINTS = Template(
    id="T_season_constructor_points", intent="season_overview",
    required=("year",), optional=("round", "limit"), defaults={"limit": 5},
    scope=GP_POINTS + " With a round number, points are summed up to that round. These are summed"
          " race points, not official standings (before 1979 only a team's best car scored).",
    cypher="""
MATCH (:Season {year: $year})<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE $round IS NULL OR race.round <= $round
WITH team, sum(res.points) AS points,
     count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS wins,
     max(race.round) AS lastRound
RETURN $year AS Season, team.constructor_name AS Constructor, points AS Grand_Prix_Points,
       wins AS Wins, lastRound AS Last_Round_Counted
ORDER BY Grand_Prix_Points DESC, Wins DESC, Constructor
LIMIT $limit
""")

SEASON_WINNERS = Template(
    id="T_season_winners", intent="season_overview",
    required=("year",), scope="The winner of each Grand Prix in the season.",
    cypher="""
MATCH (:Season {year: $year})<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor)
WHERE res.position = 1
WITH race, d, team
ORDER BY race.round, d.surname
WITH collect({round: race.round, race: race.name, driver: d.forename + ' ' + d.surname,
              team: team.constructor_name}) AS items
WITH items, reduce(seen = [], x IN items |
       CASE WHEN x.driver IN seen THEN seen ELSE seen + x.driver END) AS winners
UNWIND items AS i
RETURN $year AS Season, i.round AS Round, i.race AS Race, i.driver AS Winner, i.team AS Constructor,
       size(winners) AS Different_Winning_Drivers
LIMIT 30
""")

SEASON_PARTICIPANTS = Template(
    id="T_season_participants", intent="season_overview",
    required=("year",), optional=("kind",), defaults={"kind": "driver"},
    scope="Participation means appearing in a race result, which includes entries that did not start.",
    cypher="""
MATCH (:Season {year: $year})<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result),
      (res)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor)
WITH CASE $kind WHEN 'team' THEN team.constructor_name ELSE d.forename + ' ' + d.surname END AS name,
     count(DISTINCT race) AS races
ORDER BY races DESC, name
WITH collect({name: name, races: races}) AS items
UNWIND items AS i
RETURN $year AS Season, $kind AS Kind, i.name AS Name, i.races AS Races_Entered,
       size(items) AS Total_Participants
LIMIT 120
""")

TEAM_CHANGES = Template(
    id="T_team_changes", intent="season_overview",
    required=("year_from", "year_to"),
    scope="Compares each driver's primary team in the two seasons only (the one with most entries;"
          " ties go to the lower constructor id). Only drivers with entries in both. A renamed team"
          " counts as a change.",
    cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:FOR_CONSTRUCTOR]->(t:Constructor)
WHERE s.year IN [$year_from, $year_to]
WITH d, s.year AS year, t, count(res) AS entries
ORDER BY entries DESC, t.constructorId ASC
WITH d, year, head(collect(t)) AS primary
ORDER BY year
WITH d, collect(primary) AS teams
WHERE size(teams) = 2 AND teams[0].constructorId <> teams[1].constructorId
WITH d, teams
ORDER BY d.surname, d.forename
WITH collect({driver: d.forename + ' ' + d.surname, before: teams[0].constructor_name,
              after: teams[1].constructor_name}) AS items
UNWIND items AS i
RETURN i.driver AS Driver, $year_from AS From_Season, i.before AS Old_Team,
       $year_to AS To_Season, i.after AS New_Team, size(items) AS Drivers_Changed
LIMIT 60
""")

# ------------------------------------------------------------------ driver_info

DRIVER_SEARCH = Template(
    id="T_driver_search", intent="driver_performance",
    optional=("nationality", "birth_year"),
    scope="Drivers recorded in the knowledge graph.",
    cypher="""
MATCH (d:Driver)
WHERE ($nationality IS NULL OR d.nationality = $nationality)
  AND ($birth_year IS NULL OR d.dob.year = $birth_year)
WITH d
ORDER BY d.surname, d.forename
WITH collect(d) AS drivers
UNWIND drivers AS d
RETURN d.forename + ' ' + d.surname AS Driver, d.nationality AS Nationality,
       toString(d.dob) AS Date_Of_Birth, size(drivers) AS Total_Matching_Drivers
LIMIT 40
""")

DRIVER_TEAMS = Template(
    id="T_driver_teams", intent="driver_performance",
    required=("driver_id",), scope="Teams appearing in the driver's race results.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_CONSTRUCTOR]->(team:Constructor),
      (res)-[:FOR_RACE]->(race:Race)
WITH d, team, min(race.year) AS firstYear, max(race.year) AS lastYear, count(DISTINCT race) AS races
ORDER BY firstYear, lastYear, team.constructor_name
WITH d, collect({team: team.constructor_name, firstYear: firstYear, lastYear: lastYear, races: races}) AS items
UNWIND items AS i
RETURN d.forename + ' ' + d.surname AS Driver, i.team AS Constructor, i.firstYear AS First_Year,
       i.lastYear AS Last_Year, i.races AS Races, size(items) AS Total_Teams
LIMIT 25
""")

DRIVER_CAREER_SPAN = Template(
    id="T_driver_career_span", intent="driver_performance",
    required=("driver_id",), scope="First and last race entries recorded; the data ends in 2024.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(race:Race)
WITH DISTINCT d, race
ORDER BY race.date
WITH d, collect(race) AS races
RETURN d.forename + ' ' + d.surname AS Driver,
       toString(head(races).date) AS First_Race_Date, head(races).year AS First_Year,
       head(races).name AS First_Race,
       toString(last(races).date) AS Last_Race_Date, last(races).year AS Last_Year,
       last(races).name AS Last_Race, size(races) AS Race_Entries,
       size(reduce(seen = [], r IN races | CASE WHEN r.year IN seen THEN seen ELSE seen + r.year END)) AS Seasons
LIMIT 1
""")

# ------------------------------------------------------------------ constructor_info

CONSTRUCTOR_DRIVERS = Template(
    id="T_constructor_drivers", intent="constructor_performance",
    required=("constructor_id",), optional=("year_from", "year_to"),
    scope="Drivers appearing in this team's race results.",
    cypher="""
MATCH (team:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_RACE]->(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH team, d, count(DISTINCT race) AS races, min(race.year) AS firstYear, max(race.year) AS lastYear
ORDER BY races DESC, d.surname
WITH team, collect({driver: d.forename + ' ' + d.surname, races: races, firstYear: firstYear,
                    lastYear: lastYear}) AS items
UNWIND items AS i
RETURN team.constructor_name AS Constructor, i.driver AS Driver, i.races AS Races,
       i.firstYear AS First_Year, i.lastYear AS Last_Year, size(items) AS Total_Drivers
LIMIT 40
""")

CONSTRUCTOR_SEARCH = Template(
    id="T_constructor_search", intent="constructor_performance",
    required=("nationality",), scope="Renamed teams are separate constructors in this data.",
    cypher="""
MATCH (team:Constructor {constructor_nationality: $nationality})
WITH team
ORDER BY team.constructor_name
WITH collect(team.constructor_name) AS names
UNWIND names AS name
RETURN $nationality AS Nationality, name AS Constructor, size(names) AS Total_Constructors
LIMIT 60
""")

DRIVERS_FOR_BOTH = Template(
    id="T_drivers_for_both", intent="constructor_performance",
    required=("constructor_id", "constructor2_id"),
    scope="Drivers with a race result for both teams, at any time.",
    cypher="""
MATCH (a:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(:Result)-[:BY_DRIVER]->(d:Driver)<-[:BY_DRIVER]-(:Result)-[:FOR_CONSTRUCTOR]->(b:Constructor {constructorId: $constructor2_id})
WITH DISTINCT a, b, d
ORDER BY d.surname, d.forename
WITH a, b, collect(d.forename + ' ' + d.surname) AS names
UNWIND names AS name
RETURN a.constructor_name AS Team_1, b.constructor_name AS Team_2, name AS Driver,
       size(names) AS Total_Drivers
LIMIT 80
""")

# ------------------------------------------------------------------ records_rankings

RANK_CONSTRUCTORS = Template(
    id="T_rank_constructors", intent="constructor_performance",
    required=("metric",),
    optional=("year_from", "year_to", "circuit_id", "nationality", "limit"),
    defaults={"limit": 5, "not_started": NOT_A_START},
    scope="Team totals: wins, poles (grid position 1), starts and fastest laps count races; podiums"
          " count each car. " + GP_POINTS + " Renamed teams are separate. Fastest-lap data starts in 2004.",
    cypher="""
MATCH (team:Constructor)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
  AND ($nationality IS NULL OR team.constructor_nationality = $nationality)
WITH team,
     count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS wins,
     count(CASE WHEN res.position <= 3 THEN 1 END) AS podiums,
     count(DISTINCT CASE WHEN res.grid = 1 THEN race END) AS poles,
     sum(res.points) AS points,
     count(DISTINCT CASE WHEN NOT st.status IN $not_started THEN race END) AS starts,
     count(DISTINCT CASE WHEN res.rank = 1 THEN race END) AS fastestLaps
WITH team, CASE $metric
          WHEN 'wins' THEN wins WHEN 'podiums' THEN podiums WHEN 'poles' THEN poles
          WHEN 'points' THEN points WHEN 'starts' THEN starts
          WHEN 'fastest_laps' THEN fastestLaps END AS value
WHERE value > 0
RETURN team.constructor_name AS Constructor, $metric AS Metric, value AS Value
ORDER BY Value DESC, Constructor
LIMIT $limit
""")





# ------------------------------------------------------------------ pre-race facts (Section 4)
# Not chat intents. Only races strictly before $before_date ("YYYY-MM-DD") are used.

PRE_DRIVER_CIRCUIT = Template(
    id="T_pre_driver_circuit_record", intent="podium_prediction",
    required=("driver_id", "circuit_id", "before_date"), defaults={"not_started": NOT_A_START},
    scope="The driver's record at this circuit in races before the given date.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id}),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE race.date < date($before_date)
RETURN d.forename + ' ' + d.surname AS Driver, c.circuit_name AS Circuit,
       count(DISTINCT CASE WHEN NOT st.status IN $not_started THEN race END) AS Starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN race END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN race END) AS Podiums,
       round(avg(res.positionOrder), 2) AS Average_Finishing_Order,
       min(race.year) AS First_Season, max(race.year) AS Last_Season
LIMIT 1
""")

PRE_CONSTRUCTOR_RELIABILITY = Template(
    id="T_pre_constructor_reliability", intent="podium_prediction",
    required=("constructor_id", "before_date"), optional=("since_date",),
    scope="Share of the team's car entries classified ('Finished' or '+...') in races before the"
          " given date, optionally from since_date.",
    cypher="""
MATCH (team:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE race.date < date($before_date)
  AND ($since_date IS NULL OR race.date >= date($since_date))
WITH team, count(res) AS entries,
     count(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 END) AS classified,
     min(race.date) AS firstDate, max(race.date) AS lastDate
RETURN team.constructor_name AS Constructor, entries AS Car_Entries, classified AS Classified,
       round(toFloat(classified) / entries, 4) AS Classified_Finish_Rate,
       toString(firstDate) AS First_Race_Date, toString(lastDate) AS Last_Race_Date
LIMIT 1
""")

PRE_DRIVER_RECENT = Template(
    id="T_pre_driver_recent_results", intent="podium_prediction",
    required=("driver_id", "before_date"), optional=("limit",), defaults={"limit": 5},
    scope="The driver's most recent race entries before the given date, newest first.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race),
      (res)-[:FOR_CONSTRUCTOR]->(team:Constructor),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE race.date < date($before_date)
RETURN d.forename + ' ' + d.surname AS Driver, toString(race.date) AS Date, race.name AS Race,
       team.constructor_name AS Constructor, res.grid AS Grid,
       res.positionOrder AS Finishing_Order, res.points AS Points, st.status AS Status
ORDER BY Date DESC
LIMIT $limit
""")

# ------------------------------------------------------------------ recorded issues

_ISSUE_OPTIONS = ("driver_id", "constructor_id", "circuit_id", "race_id", "year_from", "year_to",
                  "issue_statuses", "issue_outcome", "limit")
_ISSUE_DEFAULTS = {"issue_statuses": ISSUE_STATUSES, "issue_outcome": None, "limit": 30,
                   "issue_groups": GROUPS, "issue_families": FAMILIES, "ambiguous_statuses": AMBIGUOUS}
_ISSUE_SCOPE = (
    "Recorded Result-entry labels, not verified root causes or unique physical incidents. "
    "Outcome and reason are separate; numeric classification does not prove physical finishing. "
    "R means recorded retirement; W withdrawal; F failure to qualify; N not classified; "
    "D disqualification; E exclusion. Withdrawal does not universally mean did not start. "
    "Never infer an actual start or retirement from grid zero or zero laps. "
    "Generic labels remain unspecified. Mechanical groups are conservative analyst groupings. "
    "Counts are Result entries; historical shared entries are not deduplicated. "
    "No retirement rates or causal explanations are calculated. Output is limited to the rows shown."
)
_ISSUE_ROWS = """
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_CONSTRUCTOR]->(team:Constructor),
      (res)-[:HAS_STATUS]->(st:Status), (res)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season),
      (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE ($driver_id IS NULL OR d.driverId = $driver_id)
  AND ($constructor_id IS NULL OR team.constructorId = $constructor_id)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
  AND ($race_id IS NULL OR race.raceId = $race_id)
  AND ($year_from IS NULL OR s.year >= $year_from)
  AND ($year_to IS NULL OR s.year <= $year_to)
  AND st.status IN $issue_statuses
  AND ($issue_outcome IS NULL OR res.positionText = $issue_outcome)
"""
_ISSUE_RETURN = """
RETURN d.forename + ' ' + d.surname AS Driver, team.constructor_name AS Constructor,
       s.year AS Year, race.name AS Race, st.status AS Recorded_Reason,
       res.positionText AS Outcome_Code,
       CASE WHEN res.positionText =~ '[0-9]+' THEN 'numeric classification'
            WHEN res.positionText = 'R' THEN 'recorded retirement'
            WHEN res.positionText = 'W' THEN 'withdrawal'
            WHEN res.positionText = 'F' THEN 'failed to qualify'
            WHEN res.positionText = 'N' THEN 'not classified'
            WHEN res.positionText = 'D' THEN 'disqualified'
            WHEN res.positionText = 'E' THEN 'excluded' ELSE 'unknown' END AS Recorded_Outcome,
       $issue_groups[st.status] AS Reason_Group,
       $issue_families[st.status] AS Mechanical_Family,
       st.status IN $ambiguous_statuses AS Reason_Ambiguous
"""
ISSUE_EVENT = Template(
    id="T_issue_event", intent="recorded_issues", required=("race_id",),
    optional=tuple(x for x in _ISSUE_OPTIONS if x != "race_id"), defaults=_ISSUE_DEFAULTS,
    scope=_ISSUE_SCOPE, cypher=_ISSUE_ROWS + _ISSUE_RETURN + """
ORDER BY Driver, Constructor, Recorded_Reason, Outcome_Code
LIMIT $limit
""")
ISSUE_EVENTS = Template(
    id="T_issue_events", intent="recorded_issues", optional=_ISSUE_OPTIONS, defaults=_ISSUE_DEFAULTS,
    scope=_ISSUE_SCOPE, cypher=_ISSUE_ROWS + _ISSUE_RETURN + """
ORDER BY Year DESC, Race, Driver, Constructor, Recorded_Reason, Outcome_Code
LIMIT $limit
""")
ISSUE_SUMMARY = Template(
    id="T_issue_summary", intent="recorded_issues", optional=_ISSUE_OPTIONS,
    defaults={**_ISSUE_DEFAULTS, "limit": 10}, scope=_ISSUE_SCOPE,
    cypher=_ISSUE_ROWS + """
WITH res, st ORDER BY res.positionText
RETURN st.status AS Recorded_Reason, collect(DISTINCT res.positionText) AS Outcome_Codes,
       $issue_groups[st.status] AS Reason_Group,
       $issue_families[st.status] AS Mechanical_Family,
       st.status IN $ambiguous_statuses AS Reason_Ambiguous, count(res) AS Entry_Count
ORDER BY Entry_Count DESC, Recorded_Reason
LIMIT $limit
""")
ISSUE_COMPARISON = Template(
    id="T_issue_comparison", intent="recorded_issues", required=("year_from", "year_to"),
    optional=tuple(x for x in _ISSUE_OPTIONS if x not in ("year_from", "year_to")),
    defaults=_ISSUE_DEFAULTS,
    scope=_ISSUE_SCOPE + " Compares raw counts per season; exposure differs, so counts are not failure probabilities.",
    cypher=_ISSUE_ROWS + """
WITH res, st, s ORDER BY res.positionText
RETURN s.year AS Year, st.status AS Recorded_Reason, collect(DISTINCT res.positionText) AS Outcome_Codes,
       $issue_groups[st.status] AS Reason_Group,
       st.status IN $ambiguous_statuses AS Reason_Ambiguous, count(res) AS Entry_Count
ORDER BY Year, Entry_Count DESC, Recorded_Reason
LIMIT $limit
""")

PRE_RACE_TEMPLATES = (PRE_DRIVER_CIRCUIT, PRE_CONSTRUCTOR_RELIABILITY, PRE_DRIVER_RECENT)

TEMPLATES = {t.id: t for t in (
    DRIVER_STATS, DRIVER_RESULTS, DRIVER_BY_SEASON,
    CONSTRUCTOR_STATS, CONSTRUCTOR_SPLIT, CONSTRUCTOR_BY_SEASON,
    H2H_TEAMMATES, H2H_TOTALS, H2H_GRID, H2H_CONSTRUCTORS,
    RACE_CLASSIFICATION, RACE_DRIVER_RESULT, RACE_TEAM_RESULT,
    RACE_FASTEST_LAP, RACE_DETAILS,
    CIRCUIT_PROFILE, CIRCUIT_WINNERS, CIRCUIT_SEARCH,
    RACE_QUALIFYING, DRIVER_QUALIFYING_RACE, DRIVER_POLES, DRIVER_Q3, RACE_GRID_GAINS,
    PITSTOP_EXTREMES, RACE_PITSTOPS, RACE_PITSTOP_AVERAGE, DRIVER_PITSTOPS_RACE,
    DRIVER_PITSTOPS_SEASON, TEAM_PITSTOPS_RACE,
    SEASON_CALENDAR, SEASON_DRIVER_POINTS, SEASON_CONSTRUCTOR_POINTS, SEASON_WINNERS,
    SEASON_PARTICIPANTS, TEAM_CHANGES,
    DRIVER_PROFILE, DRIVER_SEARCH, DRIVER_TEAMS, DRIVER_CAREER_SPAN,
    CONSTRUCTOR_PROFILE, CONSTRUCTOR_DRIVERS, CONSTRUCTOR_SEARCH, DRIVERS_FOR_BOTH,
    RANK_DRIVERS, RANK_CONSTRUCTORS,
    ISSUE_EVENT, ISSUE_SUMMARY, ISSUE_EVENTS, ISSUE_COMPARISON,
    *PRE_RACE_TEMPLATES,
)}
