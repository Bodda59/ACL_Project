"""Review the retrieval layer (Section 2) against the live graph and save the evidence.

Runs, with no language model and no turn log:
  1. every Cypher template: directions against the live schema, read-only, LIMIT or aggregation,
     named columns, declared parameters, and which templates have subgraph data;
  2. eval/retrieval_probes.json: out-of-scope probes, in-scope controls and the assignment's
     own example questions (numbers checked independently against the Milestone 2 CSVs).

Usage (new folder only, existing results are never overwritten):
    uv run python graph-rag/scripts/review_retrieval.py --output graph-rag/eval/results/<name>
Set PYTHONUTF8=1 on Windows.
"""
import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from acl_ms3.config import ROOT
from acl_ms3.llm.providers import ApiError
from acl_ms3.pipeline import Pipeline
from acl_ms3.retrieval.neo4j_client import GraphClient
from acl_ms3.retrieval.templates import PRE_RACE_TEMPLATES, TEMPLATES
from acl_ms3.understanding.session import Session

NODE = r"\((\w*)(?::(\w+))?(?:\s*\{[^}]*\})?\)"
TRIPLE = re.compile(NODE + r"\s*(<)?-\s*\[\s*\w*\s*:(\w+)(?:\*[^\]]*)?\]\s*-(>)?\s*(?=" + NODE + r")")
NODE_ANY = re.compile(r"\((\w+):(\w+)")
WRITE = re.compile(r"\b(CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP|LOAD\s+CSV|FOREACH)\b|apoc\.|\bCALL\b", re.I)
AGG = re.compile(r"\b(count|sum|avg|min|max|collect|percentileCont)\s*\(", re.I)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def git(*args):
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              encoding="utf-8").stdout.strip()
    except OSError:
        return ""


def live_schema(graph):
    rows = graph.run("MATCH (a)-[r]->(b) RETURN DISTINCT labels(a)[0] AS a, type(r) AS t, labels(b)[0] AS b")
    return {(r["a"], r["t"], r["b"]) for r in rows}


def audit_templates(graph):
    schema = live_schema(graph)
    all_templates = dict(TEMPLATES)
    for t in PRE_RACE_TEMPLATES:
        all_templates.setdefault(t.id, t)
    findings, hops = {}, {}
    for tid, t in all_templates.items():
        q, problems = t.cypher, []
        var_label = {}
        for v, label in NODE_ANY.findall(q):
            var_label.setdefault(v, label)
        n_rel = 0
        for m in TRIPLE.finditer(q):
            v1, l1, left, rel, right, v2, l2 = m.groups()
            l1, l2 = l1 or var_label.get(v1), l2 or var_label.get(v2)
            n_rel += 1
            if left and right:
                problems.append(f"bidirectional arrow on {rel}")
            elif not left and not right:
                problems.append(f"undirected pattern on {rel}")
            else:
                src, dst = (l2, l1) if left else (l1, l2)
                if src is None or dst is None:
                    problems.append(f"unresolved label for {rel}")
                elif (src, rel, dst) not in schema:
                    problems.append(f"wrong direction or unknown relationship: ({src})-[:{rel}]->({dst})")
        hops[tid] = n_rel
        if WRITE.search(q):
            problems.append("write or CALL keyword present")
        final = q.rsplit("RETURN", 1)[-1] if "RETURN" in q else ""
        if not re.search(r"\bLIMIT\b", final, re.I) and not AGG.search(final):
            problems.append("no LIMIT and no aggregation")
        columns = re.split(r"\bORDER BY\b|\bLIMIT\b|\bSKIP\b", final, flags=re.I)[0]
        depth, current, items = 0, "", []
        for ch in columns:
            depth += ch in "([{"
            depth -= ch in ")]}"
            if ch == "," and depth == 0:
                items.append(current)
                current = ""
            else:
                current += ch
        items.append(current)
        for item in items:
            if item.strip() and not re.search(r"\bAS\s+\w+\s*$", item.strip(), re.I):
                problems.append("unnamed column: " + " ".join(item.split())[:50])
        used = set(re.findall(r"\$(\w+)", q))
        declared = set(t.required) | set(t.optional) | set(t.defaults)
        if used - declared:
            problems.append(f"parameters used but not declared: {sorted(used - declared)}")
        notes = []
        if declared - used:
            notes.append(f"declared but unused parameters: {sorted(declared - used)}")
        findings[tid] = {"intent": t.intent, "relationship_patterns": n_rel, "problems": problems,
                         "notes": notes, "has_subgraph_data": bool(t.graph_cypher)}
    listy = []
    for tid, t in all_templates.items():
        if t.graph_cypher:
            continue
        tail = re.search(r"LIMIT\s+(\d+)\s*$", t.cypher.strip())
        if "UNWIND" in t.cypher or "LIMIT $limit" in t.cypher or (tail and int(tail.group(1)) > 1):
            listy.append(tid)
    per_intent = defaultdict(int)
    for tid, f in findings.items():
        per_intent[f["intent"]] = max(per_intent[f["intent"]], f["relationship_patterns"])
    return {
        "templates": findings,
        "summary": {"templates": len(findings),
                    "with_problems": sum(1 for f in findings.values() if f["problems"]),
                    "with_subgraph_data": sum(1 for f in findings.values() if f["has_subgraph_data"]),
                    "list_style_without_subgraph_data": listy,
                    "max_relationship_patterns_per_intent": dict(per_intent)},
    }


def new_pipeline(graph):
    def offline(*args, **kwargs):
        raise ApiError("offline")
    return Pipeline(graph=graph, chat=offline, write_log=lambda *a, **k: None)


def ask(pipeline, text, choose=None):
    session = Session()
    result = pipeline.handle(text, session, models=["groq:offline"])
    if choose and result.status == "clarify" and result.clarification:
        option = next((o for o in result.clarification.get("options", []) if choose in o["label"]), None)
        if option:
            result = pipeline.handle(option["reply"], session, models=["groq:offline"])
    return result


def run_probes(pipeline, probes):
    rows = []
    for p in probes["out_of_scope"]:
        r = ask(pipeline, p["text"])
        allowed = p.get("allowed_statuses", ["out_of_scope"])
        rows.append({"group": "out_of_scope", "id": p["id"], "text": p["text"], "expected": "/".join(allowed),
                     "status": r.status, "intent": r.intent, "template": r.template_id,
                     "ok": r.status in allowed, "detail": r.reply or ""})
    for p in probes["in_scope_controls"]:
        r = ask(pipeline, p["text"])
        want = p["expect"]
        ok = r.status == want["status"] and r.template_id == want["template"]
        rows.append({"group": "in_scope_control", "id": p["id"], "text": p["text"],
                     "expected": f"{want['status']}:{want['template']}", "status": r.status, "intent": r.intent,
                     "template": r.template_id, "ok": ok, "detail": r.reply or ""})
    for p in probes["observed_only"]:
        r = ask(pipeline, p["text"])
        rows.append({"group": "observed_only", "id": p["id"], "text": p["text"], "expected": "(not scored)",
                     "status": r.status, "intent": r.intent, "template": r.template_id, "ok": "",
                     "detail": p["note"]})
    examples = []
    for p in probes["pdf_examples"]:
        r = ask(pipeline, p["text"], p.get("choose_option_containing"))
        first = (r.rows or [{}])[0]
        mismatches = {k: {"expected": v, "got": first.get(k)} for k, v in p["expect_row"].items()
                      if first.get(k) != v}
        ok = r.status == "answer" and r.template_id == p["expect_template"] and not mismatches
        examples.append({"id": p["id"], "text": p["text"], "status": r.status, "template": r.template_id,
                         "expected_template": p["expect_template"], "mismatches": mismatches, "ok": ok})
        rows.append({"group": "pdf_example", "id": p["id"], "text": p["text"],
                     "expected": p["expect_template"], "status": r.status, "intent": r.intent,
                     "template": r.template_id, "ok": ok, "detail": json.dumps(mismatches) if mismatches else ""})
    return rows, examples


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="New folder; existing results are never overwritten")
    parser.add_argument("--probes", type=Path, default=ROOT / "eval" / "retrieval_probes.json")
    parser.add_argument("--label", default="", help="Short note stored in the manifest, e.g. 'before fix'")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    probes = json.loads(args.probes.read_text(encoding="utf-8"))
    graph = GraphClient()
    try:
        audit = audit_templates(graph)
        rows, examples = run_probes(new_pipeline(graph), probes)
    finally:
        graph.close()

    write_json(args.output / "template_audit.json", audit)
    write_json(args.output / "pdf_examples.json", examples)
    with (args.output / "probe_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def count(group):
        scored = [r for r in rows if r["group"] == group]
        return {"passed": sum(1 for r in scored if r["ok"] is True), "total": len(scored)}

    summary = {"out_of_scope": count("out_of_scope"), "in_scope_controls": count("in_scope_control"),
               "pdf_examples": count("pdf_example"), "template_audit": audit["summary"],
               "failed_probe_ids": [r["id"] for r in rows if r["ok"] is False]}
    write_json(args.output / "summary.json", summary)

    sources = sorted((ROOT / "src" / "acl_ms3").rglob("*.py"))
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(), "label": args.label,
        "purpose": "Retrieval-layer review: template audit plus out-of-scope probes, controls and PDF examples.",
        "limitation": "Probe questions were written after a first review exposed failures, so this is a regression "
                      "set, not an unseen benchmark. No language model was called.",
        "git_commit": git("rev-parse", "HEAD"), "git_uncommitted_files": git("status", "--short").splitlines(),
        "python": platform.python_version(), "probes_file": str(args.probes.relative_to(ROOT)),
        "probes_sha256": fingerprint(args.probes),
        "fingerprints": {str(p.relative_to(ROOT)): fingerprint(p) for p in sources},
    }
    write_json(args.output / "manifest.json", manifest)

    lines = [f"# Retrieval review ({args.label or 'run'})", "",
             f"- Out-of-scope probes refused: {summary['out_of_scope']['passed']}/{summary['out_of_scope']['total']}",
             f"- In-scope controls unchanged: {summary['in_scope_controls']['passed']}/{summary['in_scope_controls']['total']}",
             f"- PDF examples matching the CSV-checked numbers: {summary['pdf_examples']['passed']}/{summary['pdf_examples']['total']}",
             f"- Templates audited: {audit['summary']['templates']}, with problems: {audit['summary']['with_problems']}",
             f"- Templates with subgraph data: {audit['summary']['with_subgraph_data']}/{audit['summary']['templates']}",
             "", "## Failed probes", ""]
    for r in rows:
        if r["ok"] is False:
            lines.append(f"- {r['id']} `{r['text']}` expected {r['expected']}, got {r['status']}"
                         f"{(' / ' + r['template']) if r['template'] else ''}")
    (args.output / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("out_of_scope", "in_scope_controls", "pdf_examples")}))
    print("Saved", args.output)


if __name__ == "__main__":
    main()
