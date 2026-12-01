"""End-to-end run against the real graph. Usage:

    uv run python scripts/demo.py                       # scripted conversation
    uv run python scripts/demo.py "Who won the 2019 German Grand Prix?"
    uv run python scripts/demo.py --model groq:<name>   # add a model
"""
import argparse
import json
import sys

from acl_ms3.pipeline import Pipeline
from acl_ms3.understanding.session import Session

SCRIPT = [
    "Who won the 2019 German Grand Prix?",
    "How many podiums did Leclerc get in 2022?",
    "And in 2020?",
    "What about Norris?",
    "What's the weather in Cairo?",
    "And in 2023?",
    "How reliable was Williams between 2014 and 2021?",
    "Who finished ahead more often, Norris or Ricciardo at McLaren?",
    "Which driver gained the most places from the grid at Monza in 2021?",
    "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
    "Who scored the most Grand Prix points in 2016?",
    "Where is Suzuka?",
    "What is Alonso's nationality?",
    "What nationality is Ferrari?",
    "Who has the most wins at Monaco?",
    "Which seasons does the database cover?",
    "How many wins does Schumacher have?",
    "Michael Schumacher",
    "Predict Norris at the 2024 Miami Grand Prix from P3.",
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", nargs="*")
    parser.add_argument("--model", action="append")
    args = parser.parse_args()
    pipeline, session = Pipeline(), Session()
    for message in args.messages or SCRIPT:
        result = pipeline.handle(message, session, models=args.model)
        print(f"\n> {message}")
        print(f"  status={result.status} intent={result.intent} template={result.template_id}")
        if result.entities:
            print("  entities:", {s: f"{e['label']} ({e['source']})" for s, e in result.entities.items()})
        if result.params:
            print("  params:", {k: v for k, v in result.params.items() if k != "not_started"})
        for row in result.rows[:3]:
            print("  row:", json.dumps(row, ensure_ascii=False, default=str))
        if result.graph:
            print(f"  graph: {len(result.graph['nodes'])} nodes, {len(result.graph['edges'])} edges")
        for answer in result.answers:
            print(f"  [{answer['model']}] {answer['error'] or ''} latency={answer['latency_s']}")
            print("   ", answer["text"][:300].replace("\n", "\n    "))
        if result.reply:
            print("  reply:", result.reply)
        if result.clarification and result.clarification["options"]:
            print("  options:", [o["label"] for o in result.clarification["options"]])
        if result.prediction:
            print("  prediction:", result.prediction)


if __name__ == "__main__":
    main()
