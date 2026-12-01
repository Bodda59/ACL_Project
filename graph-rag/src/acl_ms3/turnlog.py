"""One JSON line per turn in eval/results/turns.jsonl. Contains no keys or credentials."""
import json
import os
from pathlib import Path

from acl_ms3.config import RESULTS


def write(record: dict, path: Path | None = None):
    path = path or Path(os.getenv("TURN_LOG", RESULTS / "turns.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
