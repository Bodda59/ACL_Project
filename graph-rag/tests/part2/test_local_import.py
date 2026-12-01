"""Local-import guard checks; no server connection or graph writes."""
import importlib.util

import pytest
from acl_ms3.config import ROOT

spec = importlib.util.spec_from_file_location(
    "local_import", ROOT / "scripts/import_local_graph.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def test_local_settings_and_empty_password_do_not_require_a_connection():
    assert helper.local_connection({}) == ("neo4j://127.0.0.1:7687", "neo4j", "neo4j")
    assert helper.local_connection({"NEO4J_URI": "bolt://localhost:7687"})[0] == "bolt://localhost:7687"


@pytest.mark.parametrize("settings", [
    {"NEO4J_URI": "neo4j+s://example.databases.neo4j.io"},
    {"NEO4J_URI": "neo4j://example.com:7687"},
    {"NEO4J_URI": "neo4j://localhost.example.com:7687"},
    {"NEO4J_URI": "neo4j://user:password@localhost:7687"},
    {"NEO4J_DATABASE": "system"},
])
def test_refuses_nonlocal_or_system_database(settings):
    with pytest.raises(ValueError):
        helper.local_connection(settings)
