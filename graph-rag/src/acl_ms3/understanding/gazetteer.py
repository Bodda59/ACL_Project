"""Entity names, built from the knowledge graph itself and saved to data/gazetteer.json.

Rebuild with:  uv run python -m acl_ms3.understanding.gazetteer
Hand-written nicknames live in data/aliases.json.
"""
import json
import os
import re
import unicodedata
from collections import defaultdict
from functools import cached_property
from pathlib import Path

from acl_ms3.config import DATA

PATH = Path(os.getenv("GAZETTEER_PATH") or DATA / "gazetteer.json")

QUERIES = {
    "drivers": """
        MATCH (d:Driver)
        OPTIONAL MATCH (d)<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(r:Race)
        RETURN d.driverId AS id, d.driverRef AS ref, d.code AS code, d.forename AS forename,
               d.surname AS surname, d.nationality AS nationality,
               collect(DISTINCT r.raceId) AS race_ids
        ORDER BY id LIMIT 5000""",
    "constructors": """
        MATCH (c:Constructor)
        OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(r:Race)
        RETURN c.constructorId AS id, c.constructorRef AS ref, c.constructor_name AS name,
               c.constructor_nationality AS nationality, collect(DISTINCT r.year) AS years
        ORDER BY id LIMIT 2000""",
    "circuits": """
        MATCH (c:Circuit)
        OPTIONAL MATCH (c)<-[:AT_CIRCUIT]-(r:Race)
        RETURN c.circuitId AS id, c.circuitRef AS ref, c.circuit_name AS name,
               c.circuit_loc AS location, c.circuit_country AS country,
               collect(DISTINCT r.year) AS years
        ORDER BY id LIMIT 1000""",
    "races": """
        MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
        RETURN r.raceId AS id, r.name AS name, r.year AS year, c.circuitId AS circuit_id
        ORDER BY id LIMIT 5000""",
}


def normalise(text: str) -> str:
    """Lower case, no accents, no possessive, punctuation to single spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = re.sub(r"[’']s\b", "", text)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


class Gazetteer:
    def __init__(self, data: dict, aliases: dict):
        self.drivers = {d["id"]: d for d in data["drivers"]}
        self.constructors = {c["id"]: c for c in data["constructors"]}
        self.circuits = {c["id"]: c for c in data["circuits"]}
        self.races = {r["id"]: r for r in data["races"]}
        self.aliases = aliases
        self.team_words = set(aliases["bare_words_meaning_the_team"])
        self.common_words = set(aliases["surnames_that_are_common_words"])
        for driver in self.drivers.values():
            driver["years"] = {self.races[r]["year"] for r in driver["race_ids"]}
            driver["race_ids"] = set(driver["race_ids"])

    @classmethod
    def load(cls):
        return cls(json.loads(PATH.read_text(encoding="utf-8")),
                   json.loads((DATA / "aliases.json").read_text(encoding="utf-8")))

    def label(self, kind: str, entity_id) -> str:
        if kind == "driver":
            d = self.drivers[entity_id]
            return f"{d['forename']} {d['surname']}"
        if kind == "constructor":
            return self.constructors[entity_id]["name"]
        if kind == "circuit":
            return self.circuits[entity_id]["name"]
        if kind == "race":
            r = self.races[entity_id]
            return f"{r['year']} {r['name']}"
        return str(entity_id)

    @cached_property
    def phrases(self) -> dict[str, dict[str, list]]:
        """normalised phrase -> {kind: [ids or names]}"""
        index = defaultdict(lambda: defaultdict(list))

        def add(phrase, kind, value):
            key = normalise(phrase)
            if len(key) > 1 and value not in index[key][kind]:
                index[key][kind].append(value)

        for d in self.drivers.values():
            add(f"{d['forename']} {d['surname']}", "driver", d["id"])
            add(d["surname"], "driver", d["id"])
        for c in self.constructors.values():
            add(c["name"], "constructor", c["id"])
            add(c["ref"].replace("_", " "), "constructor", c["id"])
            add(c["name"].replace(" ", ""), "constructor", c["id"])
        for c in self.circuits.values():
            add(c["name"], "circuit", c["id"])
            add(c["location"], "circuit", c["id"])
            add(c["ref"].replace("_", " "), "circuit", c["id"])
            add(c["country"], "country", c["country"])
        for r in self.races.values():
            add(r["name"], "gp", r["name"])
            add(r["name"].replace("Grand Prix", "GP"), "gp", r["name"])
        for nationality in {d["nationality"] for d in self.drivers.values()} | {
                c["nationality"] for c in self.constructors.values()} | set(
                    self.aliases.get("nationalities_with_no_drivers", [])):
            add(nationality, "nationality", nationality)

        for section, kind, table in (("drivers", "driver", self.drivers),
                                     ("constructors", "constructor", self.constructors),
                                     ("circuits", "circuit", self.circuits)):
            by_ref = {row["ref"]: row["id"] for row in table.values()}
            for alias, refs in self.aliases[section].items():
                ids = [by_ref[ref] for ref in refs if ref in by_ref]
                if ids:  # an alias replaces whatever the graph names would give
                    index[normalise(alias)][kind] = ids
        return {k: dict(v) for k, v in index.items()}

    @cached_property
    def codes(self) -> dict[str, list]:
        out = defaultdict(list)
        for d in self.drivers.values():
            if d.get("code"):
                out[d["code"]].append(d["id"])
        return dict(out)


def build(run) -> dict:
    """run: function(cypher) -> list of dict rows."""
    return {name: run(query) for name, query in QUERIES.items()}


def main():
    from acl_ms3.retrieval.neo4j_client import GraphClient

    client = GraphClient()
    data = build(client.run)
    client.close()
    PATH.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print({k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    main()
