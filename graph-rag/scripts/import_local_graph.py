"""Rebuild the MS2 graph locally without editing MS2 files.

Run in your own terminal: uv run python scripts/import_local_graph.py
If needed, the password is requested with hidden input and saved to ignored .env
only after a successful connection. No cloud destination is accepted.
"""

import argparse
import getpass
import importlib.util
import sys
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values, set_key
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable


ROOT = Path(__file__).resolve().parents[1]


def local_connection(settings):
    uri = settings.get("NEO4J_URI") or "neo4j://127.0.0.1:7687"
    parsed = urlsplit(uri)
    if (parsed.scheme not in {"neo4j", "bolt"}
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username is not None or parsed.password is not None):
        raise ValueError("Import requires a local neo4j:// or bolt:// URI without embedded credentials.")
    database = settings.get("NEO4J_DATABASE") or "neo4j"
    if database == "system":
        raise ValueError("Choose the application database, not the system database.")
    return uri, settings.get("NEO4J_USERNAME") or "neo4j", database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ms2-dir", type=Path, default=ROOT.parent / "ACL-MS2",
                        help="Existing MS2 folder containing Create_kg.py and data/ (read only).")
    args = parser.parse_args()
    source = args.ms2_dir.resolve() / "Create_kg.py"
    if not source.is_file():
        parser.error("Create_kg.py was not found. Supply --ms2-dir with the existing MS2 folder.")

    env_path = ROOT / ".env"
    if not env_path.is_file():
        parser.error("Create ACL-MS3/.env with the local database settings first.")
    settings = dotenv_values(env_path)
    uri, username, database = local_connection(settings)
    password = settings.get("NEO4J_PASSWORD")
    prompted = not password
    if prompted:
        if not sys.stdin.isatty():
            parser.error("Run this command in your own terminal to enter the password privately.")
        password = getpass.getpass("Local Neo4j password (input hidden): ")
    if not password:
        parser.error("A local database password is required.")

    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        driver.verify_connectivity()
        driver.execute_query("RETURN 1 AS ok", database_=database)
    if prompted:
        env_path.chmod(0o600)
        set_key(str(env_path), "NEO4J_PASSWORD", password, quote_mode="always")
    print("Connected to the local database. Reusing the unchanged MS2 importer.")

    spec = importlib.util.spec_from_file_location("ms2_local_import", source)
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    # Override connection reading in memory; the MS2 config and source stay untouched.
    importer.read_connection = lambda directory: (uri, (username, password), database)
    importer.main()


if __name__ == "__main__":
    try:
        main()
    except AuthError:
        raise SystemExit("Authentication failed. Check the password for the running local instance.") from None
    except ServiceUnavailable:
        raise SystemExit("Cannot reach local Neo4j. Start the instance and check its connection URI.") from None
    except ValueError as error:
        raise SystemExit(str(error)) from None
