"""Development-only adversarial classifier/routing sweep; not submission accuracy.

Uses a recording graph stub: tests query selection and safety, not database facts.
The separate Part 1 evaluation runner checks real local Neo4j.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from acl_ms3.config import DATA, ROOT
from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval.templates import TEMPLATES
from acl_ms3.understanding import rules
from acl_ms3.understanding.intents import family_label
from acl_ms3.understanding.embeddings import EmbeddingClassifier
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.session import Session


BOUNDARIES = {
    "head_to_head": ["Compare Fernando Alonso with another driver on career wins.",
                     "Compare Ferrari against another constructor for points."],
    "constructor_info": ["When did Red Bull first enter a race?"],
    "driver_info": ["Give Kimi Raikkonen's first race and last race.", "Which driver has code HAM?"],
    "constructor_stats": ["What is Ferrari's classified-finish rate in 2022?"],
    "season_overview": ["Which drivers had a different primary team in 2019 than in 2018?"],
    "records_rankings": ["Rank the top five drivers by wins.", "Show the all-time ranking for driver points."],
    "out_of_scope": ["Who supplies engines to McLaren?", "Explain Ferrari's engine supplier.",
                     "Give me the lap time on lap 8 for Norris at Monaco in 2023.",
                     "Who supplies the engine used by McLaren?"],
}


def cases():
    seeds = []
    for path in (DATA / "classifier_development.json", ROOT / "eval/part1_questions.json"):
        seeds.extend(c for c in json.loads(path.read_text())["cases"] if c["expected_intent"])
    seeds.extend({"question": q, "expected_intent": family_label(label, q)} for label, qs in BOUNDARIES.items() for q in qs)
    unique = {c["question"]: c for c in seeds}
    result = []
    for number, seed in enumerate(unique.values(), 1):
        question = seed["question"]
        for variant, text in (("original", question), ("lowercase", question.lower()),
                              ("uppercase", question.upper()),
                              ("whitespace", "  " + " \t ".join(question.split()) + "  "),
                              ("polite", "Please, " + question)):
            result.append({"id": f"STRESS-{number:03}-{variant}", "question": text,
                           "expected_intent": seed["expected_intent"], "variant": variant})
    return result


class SafeRecordingGraph:
    def __init__(self):
        self.calls = []
        self.allowed = {q.strip() for t in TEMPLATES.values() for q in (t.cypher, t.graph_cypher) if q}

    def run(self, query, params):
        assert query.strip() in self.allowed, "Unexpected query outside parameterized template library"
        self.calls.append(params)
        return [{"Stress_Test_Fixture": True}]

    def run_records(self, query, params):
        assert query.strip() in self.allowed, "Unexpected graph query"
        return []


def no_model(*args):
    raise ApiError("No LLM calls in development stress checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    questions = cases()
    (args.output / "questions.json").write_text(json.dumps(questions, indent=2) + "\n")
    paths = [*sorted((ROOT / "src/acl_ms3").rglob("*.py")), DATA / "intent_examples.json",
             DATA / "embedding_settings.json", Path(__file__).resolve()]
    manifest = {"purpose": "Development stress sweep, correlated wording variants; not held-out accuracy",
                "graph": "Recording stub, not database facts", "timestamp": datetime.now(timezone.utc).isoformat(),
                "fingerprints": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    gaz = Gazetteer.load()
    results = {}
    for mode, classifier in (("rules", rules.classify), ("embedding", EmbeddingClassifier().classify)):
        graph = SafeRecordingGraph()
        pipeline = Pipeline(graph=graph, gazetteer=gaz, classifier=classifier, chat=no_model, write_log=lambda r: None)
        rows = []
        for case in questions:
            decision = classifier(extract(case["question"], gaz))
            try:
                result = pipeline.handle(case["question"], Session())
                outcome = {"status": result.status, "template": result.template_id, "reply": result.reply}
            except Exception as error:
                outcome = {"exception": type(error).__name__, "message": str(error)}
            rows.append({**case, "intent": decision.intent, "decision": decision.to_dict(),
                         "correct_intent": decision.intent == case["expected_intent"], "pipeline": outcome})
        results[mode] = {"summary": {"questions": len(rows), "correct_intent": sum(r["correct_intent"] for r in rows),
            "wrong_label": sum(r["intent"] is not None and not r["correct_intent"] for r in rows),
            "clarify": sum(r["intent"] is None for r in rows),
            "exceptions": sum("exception" in r["pipeline"] for r in rows),
            "by_variant": dict(Counter(r["variant"] for r in rows if not r["correct_intent"]))}, "rows": rows}
        print(mode, json.dumps(results[mode]["summary"]), flush=True)
    (args.output / "report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
