"""Evaluate backend QA against explicit gold templates/slots and live graph facts.

No UI, LLM-quality scoring, prediction execution or graph writes. The LLM callback
is deliberately disabled; factual answers fall back to a direct reading of rows.
"""
import argparse
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

from acl_ms3.config import DATA, ROOT
from acl_ms3.llm.providers import ApiError
from acl_ms3.llm.prompts import STYLES
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval.neo4j_client import GraphClient
from acl_ms3.retrieval.templates import TEMPLATES
from acl_ms3.understanding import rules
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.session import Session


def resolve_slots(slots, gaz):
    """Resolve manually specified refs without the classifier or entity extractor."""
    result = {}
    for key, value in slots.items():
        if not isinstance(value, str) or ":" not in value:
            result[key] = value
            continue
        kind, reference = value.split(":", 1)
        if kind == "race":
            year, name = reference.split(" ", 1)
            matches = [i for i, r in gaz.races.items() if r["year"] == int(year) and r["name"] == name]
        else:
            tables = {"driver": gaz.drivers, "constructor": gaz.constructors, "circuit": gaz.circuits}
            if kind not in tables:
                raise ValueError(f"Unknown gold reference kind: {kind}")
            matches = [i for i, r in tables[kind].items() if r["ref"] == reference]
        if len(matches) != 1:
            raise ValueError(f"Gold reference must resolve uniquely: {value}")
        result[key] = matches[0]
    return result


def normalized_rows(rows):
    # Only recorded status sets are unordered; retain row order and duplicate rows.
    normalized = []
    for row in rows:
        row = dict(row)
        if isinstance(row.get("Recorded_Result_Status"), list):
            row["Recorded_Result_Status"] = sorted(row["Recorded_Result_Status"])
        normalized.append(json.dumps(row, sort_keys=True, default=str, ensure_ascii=False))
    return normalized


def judge(result, expected, gold, calls, model_calls):
    failures = []
    if result.intent != expected["intent"]:
        failures.append("intent")
    if result.status != expected["status"]:
        failures.append("status/clarification")
    if result.template_id != expected.get("template"):
        failures.append("query selection")
    if "slot" in expected and (result.clarification or {}).get("slot") != expected["slot"]:
        failures.append("clarification slot")
    if "option_replies" in expected:
        replies = {o["reply"] for o in (result.clarification or {}).get("options", [])}
        if replies != set(expected["option_replies"]):
            failures.append("clarification choices")
    if "reply_contains" in expected and expected["reply_contains"] not in (result.reply or "").lower():
        failures.append("explanation")
    if gold is not None:
        if result.params != gold["params"]:
            failures.append("entities/filters")
        if result.cypher != gold["cypher"]:
            failures.append("executed query")
        if normalized_rows(result.rows) != normalized_rows(gold["rows"]):
            failures.append("retrieved facts/order")
        if len(calls) != 1 or calls[0] != (gold["cypher"], gold["params"]):
            failures.append("query execution trace")
    elif calls or result.cypher is not None or result.params is not None or result.rows:
        failures.append("unexpected retrieval")
    if expected["status"] != "answer" and (model_calls or result.answers):
        failures.append("language generation called for a non-answer")
    return {"passed": not failures, "failures": failures,
            "failure_stage": failures[0] if failures else None}


class AuditedGraph:
    def __init__(self, client):
        self.client, self.calls, self.graph_calls = client, [], []

    def run(self, query, params):
        self.calls.append((query.strip(), dict(params)))
        return self.client.run(query, params)

    def run_records(self, query, params):
        self.graph_calls.append((query.strip(), dict(params)))
        return self.client.run_records(query, params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output folder; existing results are never overwritten")
    parser.add_argument("--classifier", choices=("rules", "embedding"), default="rules")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval/qa_final_questions.json",
                        help="QA specification (defaults to the final Milestone 3 test set).")
    parser.add_argument("--prompt-style", choices=STYLES, default="zero_shot")
    args = parser.parse_args()
    source = args.questions.resolve()
    spec = json.loads(source.read_text(encoding="utf-8"))
    cases = spec["cases"]
    if len(cases) < 30 or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("QA needs at least 30 uniquely identified cases")
    gaz = Gazetteer.load()
    for case in cases:
        for turn in case["turns"]:
            expected = turn["expected"]
            if expected.get("template"):
                template = TEMPLATES[expected["template"]]
                assert template.intent == expected["intent"]
                template.params(resolve_slots(expected["slots"], gaz))

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / source.name).write_bytes(source.read_bytes())
    paths = [source, Path(__file__).resolve(), *sorted((ROOT / "src/acl_ms3").rglob("*.py")),
             *sorted(DATA.glob("*.json"))]
    manifest = {"timestamp_before_run": datetime.now(timezone.utc).isoformat(),
                "classifier": args.classifier,
                "prompt_style": args.prompt_style,
                "scope": "Backend functional QA on known supported wording; not unseen classifier accuracy or LLM quality",
                "gold": "Manually specified template and slots; expected facts queried at evaluation time",
                "limitations": "Gold template correctness is supported by separate CSV fact checks; this runner does not independently recompute every query's mathematics. No UI or prediction evaluation.",
                "fingerprints": {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    classifier = rules.classify
    if args.classifier == "embedding":
        from acl_ms3.understanding.embeddings import EmbeddingClassifier
        classifier = EmbeddingClassifier().classify

    model_calls = []
    def disabled_chat(*args):
        model_calls.append(True)
        raise ApiError("Language generation intentionally disabled for backend QA")

    client = GraphClient()
    graph = AuditedGraph(client)
    pipeline = Pipeline(graph=graph, gazetteer=gaz, classifier=classifier,
                        chat=disabled_chat, write_log=lambda r: None)
    results = []
    try:
        for case in cases:
            session, turns = Session(), []
            for number, turn in enumerate(case["turns"], 1):
                expected = turn["expected"]
                gold = None
                if expected.get("template"):
                    template = TEMPLATES[expected["template"]]
                    params = template.params(resolve_slots(expected["slots"], gaz))
                    gold = {"template": template.id, "cypher": template.cypher.strip(), "params": params,
                            "rows": client.run(template.cypher, params), "scope": template.scope}
                    if bool(gold["rows"]) != (expected["status"] == "answer"):
                        raise ValueError(f"Gold data disagrees with expected answer/no-data status: {case['id']}")
                graph.calls.clear(); graph.graph_calls.clear(); model_calls.clear()
                result = pipeline.handle(turn["question"], session, models=["qa:generation-disabled"],
                                         prompt_style=args.prompt_style)
                turns.append({"turn": number, "question": turn["question"], "expected": expected, "gold": gold,
                    **judge(result, expected, gold, graph.calls, model_calls),
                    "actual": {"intent": result.intent, "status": result.status, "template": result.template_id,
                               "params": result.params, "rows": result.rows, "reply": result.reply,
                               "clarification": result.clarification,
                               "graph_nodes": len((result.graph or {}).get("nodes", [])),
                               "graph_edges": len((result.graph or {}).get("edges", []))}})
            results.append({"id": case["id"], "category": case["category"],
                            "passed": all(t["passed"] for t in turns), "turns": turns})
    finally:
        client.close()

    summary = {"cases": len(results), "passed_cases": sum(c["passed"] for c in results),
               "turns": sum(len(c["turns"]) for c in results),
               "passed_turns": sum(t["passed"] for c in results for t in c["turns"]),
               "query_fact_turns": sum(t["gold"] is not None for c in results for t in c["turns"])}
    (args.output / "report.json").write_text(json.dumps({"manifest": manifest, "summary": summary, "cases": results},
                                                       indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    with (args.output / "qa_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "category", "turn", "question", "expected_status", "actual_status", "expected_template", "actual_template", "passed", "failures"])
        for c in results:
            for t in c["turns"]:
                writer.writerow([c["id"], c["category"], t["turn"], t["question"], t["expected"]["status"],
                    t["actual"]["status"], t["expected"].get("template"), t["actual"]["template"],
                    t["passed"], "; ".join(t["failures"])])
    text = ["# Backend QA results", "", f"Classifier: {args.classifier}; prompt style: {args.prompt_style}. Cases: {summary['passed_cases']}/{summary['cases']}; turns: {summary['passed_turns']}/{summary['turns']}.",
            "", "Gold facts are the explicit correct template's live results, not handwritten F1 numbers or the pipeline's selected query.",
            "No LLM, UI, or prediction model was evaluated. This is functional QA, not unseen classifier accuracy.",
            "", "Full expected/actual parameters, facts and failures are in report.json; the readable question list is qa_results.csv."]
    (args.output / "review.md").write_text("\n".join(text) + "\n")
    print(json.dumps(summary))
    for c in results:
        for t in c["turns"]:
            if not t["passed"]:
                print(c["id"], t["turn"], t["question"], "; ".join(t["failures"]))
    print("Saved", args.output)


if __name__ == "__main__":
    main()
