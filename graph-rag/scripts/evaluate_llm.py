"""Freeze verified QA contexts, compare models/styles, and export human rating sheets.

--prepare uses read-only Neo4j. --run uses only frozen contexts and provider APIs.
Both can be rerun: contexts are immutable; completed answers are never called twice.
Literal screens find review candidates; they are NOT semantic correctness scores.
"""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import html
import json
from pathlib import Path
import re
import time
import unicodedata

from acl_ms3.config import ROOT
from acl_ms3.llm import prompts, providers
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval.neo4j_client import GraphClient
from acl_ms3.retrieval.templates import TEMPLATES
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.session import Session
from acl_ms3.understanding.intents import LABELS
from evaluate_qa import AuditedGraph, judge, resolve_slots

try:
    import fcntl          # Linux and macOS
except ImportError:       # Windows has no fcntl; msvcrt gives the same non-blocking lock
    fcntl = None
    import msvcrt


def lock_exclusive(handle):
    """Take a non-blocking exclusive lock on an open file; raise BlockingIOError if it is held."""
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise BlockingIOError from None


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def prepare(output):
    source = ROOT / "eval/llm_questions.json"
    models = providers.available_models()
    if len(models) < 3 or len(set(models)) != len(models):
        raise ValueError("Set LLM_MODELS to at least three distinct model IDs before preparing the comparison")
    gaz = Gazetteer.load()
    captured = []
    def capture(model, messages):
        captured.append(messages)
        raise providers.ApiError("Evaluation preparation: generation disabled")
    client = GraphClient()
    graph = AuditedGraph(client)
    pipeline = Pipeline(graph=graph, gazetteer=gaz, chat=capture, write_log=lambda r: None)
    contexts = []
    try:
        for case in json.loads(source.read_text())["cases"]:
            session = Session()
            for number, turn in enumerate(case["turns"], 1):
                expected = turn["expected"]
                gold = None
                if expected.get("template"):
                    t = TEMPLATES[expected["template"]]
                    params = t.params(resolve_slots(expected["slots"], gaz))
                    gold = {"cypher": t.cypher.strip(), "params": params,
                            "rows": client.run(t.cypher, params), "scope": t.scope}
                    if bool(gold["rows"]) != (expected["status"] == "answer"):
                        raise ValueError(f"Gold status mismatch: {case['id']}")
                captured.clear(); graph.calls.clear()
                result = pipeline.handle(turn["question"], session, models=["evaluation:disabled"])
                check = judge(result, expected, gold, graph.calls, captured)
                if not check["passed"]:
                    raise ValueError(f"{case['id']}/{number}: {check['failures']}")
                messages = {}
                if result.status == "answer":
                    for style in prompts.STYLES:
                        messages[style] = prompts.build(result.message, result.intent, result.entities,
                            result.rows, result.scope_note, style=style,
                            request_context=result.request_context, parameters=result.params)
                    assert messages["zero_shot"] == captured[0]
                contexts.append({"id": f"{case['id']}/{number}", "category": case["category"],
                    "question": turn["question"], "intent": result.intent, "status": result.status,
                    "gold": gold, "entities": result.entities, "request_context": result.request_context,
                    "system_reply": result.reply, "prediction": result.prediction,
                    "grading": turn.get("grading"), "messages": messages})
    finally:
        client.close()
    for context in contexts:
        if context["status"] == "answer":
            screen(context, "")  # Validate grading columns before any paid API call.
    # Never save a partially verified set.
    output.mkdir(parents=True, exist_ok=True)
    paths = [source, Path(__file__).resolve(), *sorted((ROOT / "src/acl_ms3").rglob("*.py")),
             *sorted((ROOT / "data").glob("*.json"))]
    dump(output / "manifest.json", {"created": datetime.now(timezone.utc).isoformat(),
        "models": models, "intent_labels": list(LABELS), "max_completion_tokens": 3072,
        "limitations": "Known development wording; literal screens are review aids, not correctness/faithfulness. System refusals are not model refusals. Prediction explanations excluded. Human ratings remain blank.",
        "fingerprints": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
    (output / source.name).write_bytes(source.read_bytes())
    dump(output / "contexts.json", contexts)
    print(f"Verified {len(contexts)} turns; {sum(c['status']=='answer' for c in contexts)} generation contexts.", flush=True)


def normalized(text):
    text = "".join(" " if unicodedata.category(ch) == "Pd" else ch for ch in html.unescape(str(text)))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.findall(r"[a-z0-9]+", text.replace("grand prix", "gp")))


def numbers(text):
    text = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", str(text), flags=re.IGNORECASE)
    return {str(Decimal(n.replace(",", "")).normalize()) for n in
            re.findall(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?!\w)", str(text))}


def screen(context, answer):
    """Literal-only hints. Does not check which number belongs to which driver."""
    rows = context["gold"]["rows"]
    grading = context.get("grading") or {}
    if grading.get("retirements_only"):
        rows = [r for r in rows if r.get("Status") != "Finished" and not str(r.get("Status", "")).startswith("+")]
    if grading.get("where"):
        rows = [r for r in rows if all(r.get(k) == v for k, v in grading["where"].items())]
    if grading.get("rows") == "first":
        rows = rows[:1]
    targets, missing = [], []
    answer_text = normalized(answer)
    answer_numbers = numbers(answer)
    for row in rows:
        for field in grading.get("fields", []):
            if field not in row:
                raise ValueError(f"Unknown grading field {field} in {context['id']}")
            value = row[field]
            if value is None:
                continue
            targets.append(f"{field}={value}")
            if isinstance(value, (int, float)):
                present = str(Decimal(str(value)).normalize()) in answer_numbers
            else:
                present = normalized(value) in answer_text
            if not present:
                missing.append(targets[-1])
    current = {k: context.get(k) for k in ("question", "gold", "entities", "request_context")}
    # List indices may convey order, but are not invented factual counts.
    substantive_numbers = numbers(re.sub(r"(?m)^\s*\d+[.)]\s+", "", answer))
    extra = substantive_numbers - numbers(json.dumps(current, default=str, ensure_ascii=False))
    return {"target_literals": len(targets), "missing_literals": missing,
            "new_numeric_literals": sorted(extra), "review_flag": bool(missing or extra)}


def records(output):
    path = output / "answers.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def export(output):
    contexts = json.loads((output / "contexts.json").read_text())
    by_id = {c["id"]: c for c in contexts}
    answers = records(output)
    # Recompute review hints without altering immutable provider answers.
    for answer in answers:
        if not answer.get("error"):
            answer["screen"] = screen(by_id[answer["context_id"]], answer["text"])
    dump(output / "screen_review.json", [{"job_id": a["job_id"], "screen": a.get("screen"),
                                         "error": a.get("error")} for a in answers])
    expected = sum(len(c["messages"]) for c in contexts)*len(json.loads((output / "manifest.json").read_text())["models"])
    groups = defaultdict(list)
    for answer in answers:
        groups[(answer["model"], answer["style"])].append(answer)
    summary = []
    for (model, style), values in sorted(groups.items()):
        ok = [v for v in values if not v.get("error")]
        row = {"model": model, "style": style, "attempted": len(values), "completed": len(ok),
               "failed": len(values)-len(ok), "literal_review_flags": sum(v["screen"]["review_flag"] for v in ok)}
        for key in ("latency_s", "input_tokens", "output_tokens"):
            measured = [v[key] for v in ok if v.get(key) is not None]
            row[f"mean_{key}"] = round(sum(measured)/len(measured), 3) if measured else None
        summary.append(row)
    dump(output / "summary.json", {"system_turns_verified": len(contexts),
        "expected_model_answers": expected, "saved_model_answers": len(answers),
        "run_complete": len(answers) == expected,
        "review_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "system_out_of_scope_refusals": sum(c["status"] == "out_of_scope" for c in contexts),
        "prediction_handoffs": sum(c["status"] == "prediction" for c in contexts),
        "note": "Literal flags need manual review; no human or semantic scores inferred. API failures excluded from means.",
        "groups": summary})
    # Never overwrite a rater's edits on resume. A separate master always reflects progress.
    header = ["answer_id", "case", "intent", "origin", "model", "style", "question", "interpretation_context", "gold_rows", "scope", "answer", "api_error", "correct_0_or_1", "faithful_0_or_1", "fluency_1_to_5", "causal_language_0_or_1", "notes", "entities", "query_parameters", "prediction_payload"]
    rating_rows = []
    context_order = {c["id"]: i for i, c in enumerate(contexts)}
    model_order = json.loads((output / "manifest.json").read_text())["models"]
    for a in sorted(answers, key=lambda a: (context_order[a["context_id"]],
                    prompts.STYLES.index(a["style"]), model_order.index(a["model"]))):
        c = by_id[a["context_id"]]
        rating_rows.append([a["job_id"], c["id"], c["intent"], "model", a["model"], a["style"], c["question"], c["request_context"], json.dumps(c["gold"]["rows"], ensure_ascii=False), c["gold"]["scope"], a.get("text", ""), a.get("error", ""), "", "", "", "", "",
                            json.dumps(c.get("entities", {}), ensure_ascii=False),
                            json.dumps(c["gold"].get("params", {}), ensure_ascii=False), ""])
    for c in contexts:
        if c["status"] != "answer":
            rating_rows.append([c["id"], c["id"], c["intent"], "system_"+c["status"], "", "", c["question"], c["request_context"], "", "", c["system_reply"], "", "", "", "", "", "Prediction explainer is outside Part 3" if c["status"] == "prediction" else "",
                                json.dumps(c.get("entities", {}), ensure_ascii=False), "",
                                json.dumps(c["prediction"], ensure_ascii=False) if c.get("prediction") is not None else ""])
    for name in ("rating_items.csv", "ratings_rater_1.csv", "ratings_rater_2.csv"):
        path = output / name
        if name != "rating_items.csv" and (path.exists() or len(answers) != expected):
            continue
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle); writer.writerow(header); writer.writerows(rating_rows)
    return summary


def run(output, delay, only_models=None):
    # Prevent separate terminals from calling the same pending jobs concurrently.
    with (output / ".evaluation.lock").open("a") as lock:
        try:
            lock_exclusive(lock)
        except BlockingIOError:
            raise RuntimeError("This evaluation folder already has a running comparison") from None
        return _run_locked(output, delay, only_models)


def _run_locked(output, delay, only_models=None):
    manifest = json.loads((output / "manifest.json").read_text())
    if only_models is not None and not set(only_models) <= set(manifest["models"]):
        raise ValueError("--only-model must name a model in the frozen manifest")
    contexts = json.loads((output / "contexts.json").read_text())
    inactive = {c["intent"] for c in contexts if c["intent"] is not None} - set(LABELS)
    if inactive:
        raise ValueError(f"Frozen run uses retired intents {sorted(inactive)}; preserve it as historical and prepare a current-label run")

    def event(kind, **details):
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": kind, **details}
        with (output / "execution_events.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    event("run_started", selected_models=only_models or manifest["models"],
          runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          adapter_sha256=hashlib.sha256(Path(providers.__file__).read_bytes()).hexdigest())
    done = {a["job_id"] for a in records(output)}
    total = sum(len(c["messages"]) for c in contexts)*len(manifest["models"])
    blocked = set()
    for c in contexts:
        for style, messages in c["messages"].items():
            for model in manifest["models"]:
                if model in blocked or (only_models is not None and model not in only_models):
                    continue
                key = f"{c['id']}|{style}|{model}"
                if key in done:
                    continue
                record = {"job_id": key, "context_id": c["id"], "model": model, "style": style,
                          "timestamp": datetime.now(timezone.utc).isoformat()}
                for attempt in range(3):
                    try:
                        record.update(providers.chat(model, messages, max_completion_tokens=manifest["max_completion_tokens"]))
                        record["screen"] = screen(c, record["text"])
                        break
                    except providers.ApiError as error:
                        diagnostics = {"credential_slot": error.credential_slot,
                                       "credential_attempts": error.credential_attempts}
                        if str(error) in {"missing key", "HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404"}:
                            print(f"Provider paused: {model}: {error}. Continuing other models; this job stays pending.", flush=True)
                            blocked.add(model)
                            event("provider_paused", model=model, error=str(error), **diagnostics)
                            export(output)
                            break
                        if str(error) == "HTTP 429":
                            wait = error.retry_after_s if error.retry_after_s is not None else 20*(attempt+1)
                            event("rate_limit", model=model, retry_after_s=error.retry_after_s,
                                  suggested_wait_s=wait, **diagnostics)
                            key_results = {a["credential_slot"]: a["result"] for a in error.credential_attempts}
                            key_summary = "; ".join(f"{slot}: {status}" for slot, status in key_results.items())
                            print(f"Credentials unavailable: {model}; {key_summary or 'HTTP 429'}. "
                                  f"Progress saved; suggested cooldown {wait}s.", flush=True)
                            if error.credentials_exhausted or wait > 60 or attempt == 2:
                                blocked.add(model)
                                event("provider_paused", model=model, error=str(error), **diagnostics)
                                export(output)
                                break
                            time.sleep(max(1, wait))
                            continue
                        record.update(error=str(error), **diagnostics)
                        if error.finish_reason is not None:
                            record["finish_reason"] = error.finish_reason
                        for source, target in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
                            if source in error.usage:
                                record[target] = error.usage[source]
                        break
                if model in blocked:
                    continue
                with (output / "answers.jsonl").open("a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                done.add(key)
                credential = record.get("credential_slot")
                shown = f" [{credential}]" if credential else ""
                print(f"{len(done)}/{total} {c['id']} {style} {model}{shown}: {record.get('error', 'OK')}", flush=True)
                time.sleep(delay)
    export(output)
    event("run_finished", saved_jobs=len(done), expected_jobs=total, paused_models=sorted(blocked))
    return len(done) == total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--only-model", action="append", help="Repeat to finish available models while another provider is quota-blocked; frozen inputs stay unchanged")
    parser.add_argument("--print-items", action="store_true", help="Print existing rating items without regenerating evaluation files")
    parser.add_argument("--delay", type=float, default=1)
    args = parser.parse_args()
    if args.delay < 0:
        parser.error("--delay must be non-negative")
    if args.prepare:
        if (args.output / "contexts.json").exists():
            parser.error("Frozen contexts already exist; choose another output directory")
        prepare(args.output)
    if args.run:
        raise SystemExit(0 if run(args.output, args.delay, args.only_model) else 2)
    if not args.prepare and not args.print_items:
        print(json.dumps(export(args.output), indent=2))
    if args.print_items:
        path = args.output / "rating_items.csv"
        if not path.is_file():
            parser.error("No rating_items.csv found; prepare/run the comparison before printing its items")
        with path.open(newline="") as handle:
            for item in csv.DictReader(handle):
                print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
