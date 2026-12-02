"""Shared template parameters and pre-race prediction queries."""
from dataclasses import dataclass, field

NOT_A_START = ["Did not qualify", "Did not prequalify", "Withdrew"]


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
