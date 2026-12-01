"""Read-only Neo4j access. Every query goes through run() with parameters."""
import os

from neo4j import GraphDatabase, RoutingControl

from acl_ms3 import config  # noqa: F401  (loads .env)


class GraphClient:
    def __init__(self):
        missing = [k for k in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD") if not os.getenv(k)]
        if missing:
            raise RuntimeError("Missing settings: " + ", ".join(missing))
        self._driver = GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        )
        self._database = os.getenv("NEO4J_DATABASE") or None

    def run(self, cypher: str, params: dict | None = None) -> list[dict]:
        """Run one read query. Parameters are passed separately, never formatted into the text."""
        return [r.data() for r in self.run_records(cypher, params)]

    def run_records(self, cypher: str, params: dict | None = None) -> list:
        """Like run(), but keeps Node and Relationship objects (for the subgraph view)."""
        records, _, _ = self._driver.execute_query(
            cypher, parameters_=params or {},
            database_=self._database, routing_=RoutingControl.READ,
        )
        return records

    def close(self):
        self._driver.close()
