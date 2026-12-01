"""Freeze and evaluate Part 1 questions without tuning, graph writes, or LLM calls.

Run from ACL-MS3 with --output pointing to a new directory. Copies of inputs and
source hashes are saved before inference. Human review of the expected labels is
still needed before describing this assistant-authored set as submission gold.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from acl_ms3.config import DATA, ROOT
from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval.neo4j_client import GraphClient
from acl_ms3.understanding import rules
from acl_ms3.understanding.embeddings import EmbeddingClassifier, MIN_MARGIN, MIN_SCORE, MODEL, to_words
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.intents import LABELS
from acl_ms3.understanding.session import Session
from review_classifiers import save_csv


def no_model(*args):
    raise ApiError("Part 1 evaluation makes no LLM calls")


def metrics(rows, method):
    correct = sum(r[method]["intent"] == r["expected_intent"] for r in rows)
    abstained = sum(r[method]["intent"] is None for r in rows)
    per_intent = {}
    for label in LABELS:
        actual = [r for r in rows if r["expected_intent"] == label]
        predicted = [r for r in rows if r[method]["intent"] == label]
        tp = sum(r[method]["intent"] == label for r in actual)
        per_intent[label] = {"support": len(actual), "correct": tp,
                             "precision": tp / len(predicted) if predicted else 0.0,
                             "recall": tp / len(actual) if actual else 0.0}
    return {"cases": len(rows), "correct": correct, "accuracy": correct / len(rows),
            "wrong_label": len(rows) - correct - abstained, "clarifications": abstained,
            "per_intent": per_intent}


def check_turn(result, expected):
    actual = {"status": result.status, "intent": result.intent, "template": result.template_id,
              "slot": result.clarification["slot"] if result.clarification else None,
              "params": result.params or {}, "prediction": result.prediction or {},
              "entities": {k: v["label"] for k, v in result.entities.items()}}
    differences = []
    for key, value in expected.items():
        if key == "absent_entities":
            differences.extend(f"unexpected entity: {k}" for k in value if k in actual["entities"])
        elif isinstance(value, dict):
            differences.extend(f"{key}.{k}: expected {v!r}, got {actual[key].get(k)!r}"
                               for k, v in value.items() if k not in actual[key] or actual[key][k] != v)
        elif actual[key] != value:
            differences.append(f"{key}: expected {value!r}, got {actual[key]!r}")
    return {"actual": actual, "passed": not differences, "differences": differences,
            "reply": result.reply}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regression", action="store_true",
                        help="Mark reruns after these questions informed fixes as seen-set regression.")
    args = parser.parse_args()
    gaz = Gazetteer.load()
    source = ROOT / "eval/part1_questions.json"
    dialogue_source = ROOT / "eval/part1_conversations.json"
    cases = json.loads(source.read_text())["cases"]
    conversations = json.loads(dialogue_source.read_text())["cases"]
    counts = Counter(c["expected_intent"] for c in cases)
    assert set(counts) == set(LABELS) and min(counts.values()) >= 4
    assert len({c["id"] for c in cases}) == len(cases)
    assert all(len({c["question_type"] for c in cases if c["expected_intent"] == label}) >= 4
               for label in LABELS)
    previous = {to_words(t) for texts in json.loads((DATA / "intent_examples.json").read_text())
                ["examples"].values() for t in texts}
    previous.update(to_words(extract(c["question"], gaz).masked) for c in
                    json.loads((DATA / "classifier_development.json").read_text())["cases"])
    overlaps = [c["id"] for c in cases if to_words(extract(c["question"], gaz).masked) in previous]
    if not args.regression:
        assert not overlaps, "Known masked wording overlap; use --regression for seen development questions"

    args.output.mkdir(parents=True, exist_ok=False)
    for path in (source, dialogue_source):
        (args.output / path.name).write_bytes(path.read_bytes())
    paths = [*sorted((ROOT / "src/acl_ms3").rglob("*.py")), source, dialogue_source,
             Path(__file__).resolve(), ROOT / "scripts/review_classifiers.py",
             *sorted(DATA.glob("*.json"))]
    manifest = {"created_before_inference": datetime.now(timezone.utc).isoformat(),
                "known_wording_overlap_ids": overlaps,
                "purpose": ("Seen-set regression after baseline-informed fixes; not unseen accuracy"
                            if args.regression else "Fresh frozen evaluation snapshot; no tuning in this run"),
                "limitation": "Same assistant authored implementation and questions; human label review pending. Not a blind external benchmark.",
                "model": MODEL, "minimum_score": MIN_SCORE, "minimum_margin": MIN_MARGIN,
                "fingerprints": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in paths}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    rows = [{**case, "masked": extract(case["question"], gaz).masked} for case in cases]
    dialogue_results = {}
    with_graph = GraphClient()
    try:
        for method, classifier in (("rules", rules.classify), ("embedding", EmbeddingClassifier().classify)):
            pipeline = Pipeline(graph=with_graph, gazetteer=gaz, classifier=classifier,
                                chat=no_model, write_log=lambda r: None)
            for row in rows:
                start = perf_counter()
                decision = classifier(extract(row["question"], gaz))
                elapsed = perf_counter() - start
                result = pipeline.handle(row["question"], Session())
                expected = {"status": row.get("expected_status", "answer"),
                            "intent": row["expected_intent"], "template": row["expected_template"]}
                checked = check_turn(result, expected)
                if expected["status"] == "answer" and not result.rows:
                    checked["passed"] = False
                    checked["differences"].append("Expected retrieved rows, got none")
                stage = ("intent" if decision.intent != row["expected_intent"] else
                         "pass" if checked["passed"] else
                         "entity/clarification" if result.status == "clarify" else
                         "retrieval" if result.status in ("no_data", "error") else "routing")
                row[method] = {"intent": decision.intent, **decision.to_dict(),
                               "classification_seconds": elapsed, "pipeline": checked, "stage": stage}
            dialogue_results[method] = []
            for conversation in conversations:
                session = Session()
                turns = []
                for turn in conversation["turns"]:
                    result = pipeline.handle(turn["question"], session)
                    turns.append({**turn, **check_turn(result, turn["expected"])})
                dialogue_results[method].append({"id": conversation["id"],
                    "description": conversation["description"], "passed": all(t["passed"] for t in turns),
                    "turns": turns})
            print(method, json.dumps(metrics(rows, method)), flush=True)
    finally:
        with_graph.close()

    report = {"manifest": manifest, "summary": {m: metrics(rows, m) for m in ("rules", "embedding")},
              "rows": rows, "conversations": dialogue_results}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (args.output / "question_results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "expected_intent", "expected_template", "rules_intent",
                         "embedding_intent", "rules_stage", "embedding_stage"])
        writer.writerows([r["id"], r["question"], r["expected_intent"], r["expected_template"],
                          r["rules"]["intent"], r["embedding"]["intent"],
                          r["rules"]["stage"], r["embedding"]["stage"]] for r in rows)
    for method in ("rules", "embedding"):
        save_csv(args.output / f"intent_confusion_{method}.csv", rows, method)
        print(method, "pipeline matched", sum(r[method]["pipeline"]["passed"] for r in rows),
              "of", len(rows), "; conversation sequences matched",
              sum(c["passed"] for c in dialogue_results[method]), "of", len(conversations))
    print("Saved", args.output)


if __name__ == "__main__":
    main()
