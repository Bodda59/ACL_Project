"""Print a frozen qualitative evaluation without contacting the database or model providers."""
import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text(value):
    return escape(str(value))


def table(headings, rows, css_class=""):
    labels = "".join(f"<th>{text(h)}</th>" for h in headings)
    body = "".join("<tr>" + "".join(f"<td>{text(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<table class="{css_class}"><thead><tr>{labels}</tr></thead><tbody>{body}</tbody></table>'


def full_reference(title, value):
    evidence = text(json.dumps(value, ensure_ascii=False, indent=2))
    return f"<details><summary>{text(title)}</summary><pre>{evidence}</pre></details>"


def reference(case):
    gold = case["gold"]
    if "rows" in gold:
        grading = case["grading"]
        columns = grading["fields"]
        rows = gold["rows"][:1] if grading["rows"] == "first" else gold["rows"]
        return (table([c.replace("_", " ") for c in columns], [[r[c] for c in columns] for r in rows])
                + f'<p class="scope">{text(gold["scope"])}</p>'
                + full_reference("Full retrieved rows, parameters and query", gold))
    ranks = gold["strongest_positive"] + gold["strongest_negative"]
    verdict = "Podium" if gold["predicted_podium"] else "No podium"
    return (f'<p>Baseline {gold["baseline"]:.1%} · Final probability {gold["probability"]:.1%} · '
            f'Threshold {gold["threshold"]:.2f} · {verdict}</p>'
            + table(["Feature", "Contribution (percentage points)"],
                    [[k.replace("_", " "), f"{v * 100:+.2f}"] for k, v in ranks])
            + full_reference("All prediction evidence, including earlier races", gold))


def render(directory, destination):
    manifest = read(directory / "manifest.json")
    items = read(directory / "contexts.json")[:40]
    assert len(items) == 40 and set(Counter(c["intent"] for c in items).values()) == {4}
    models = manifest["models"]
    results = {}
    for model in models:
        path = directory / (model.partition(":")[0] + ".jsonl")
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            row = json.loads(line)
            assert model == row["model"]
            key = (row["num"], model)
            if row.get("text") or key not in results:
                results[key] = row

    page = ["""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>F1 assistant · Qualitative review · 8 December 2026</title><style>
*{box-sizing:border-box}body{max-width:870px;margin:36px auto;padding:0 20px;font:16px/1.45 system-ui,sans-serif;color:#202e2c}
h1,h2{font-family:Georgia,serif;line-height:1.15}h2{margin:.4rem 0 .8rem}h3{font-size:1rem;margin:1rem 0 .35rem}
p{margin:.45rem 0}table{border-collapse:collapse;width:100%;margin:.4rem 0 .75rem;font-size:.87rem}
td,th{border:1px solid #a6b5ad;text-align:left;padding:.3rem .48rem;overflow-wrap:anywhere}th{background:#edf2ed}
.kicker,.scope{font-size:.85rem;color:#42584e}.question{border-top:2px solid #446b59;margin:2rem 0;padding:1.2rem 0}
.response{white-space:pre-wrap;overflow-wrap:anywhere;margin:.35rem 0 .6rem;padding-left:.7rem;border-left:2px solid #647e74}
.scores th,.scores td{text-align:center}.scores td{height:2.1rem}.notes{border-bottom:1px solid #666;min-height:1.65rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}button{padding:.5rem 1rem}
@page{size:A4;margin:15mm 16mm 17mm}@media print{body{margin:0;padding:0;max-width:none;font:10pt/1.3 Arial,sans-serif}
button,details{display:none}.question{break-before:page;margin:0;padding:.5rem 0;border-top:0}
h2,h3,.kicker{break-after:avoid}table{font-size:9pt}tr,.scoreblock,.model-answer{break-inside:avoid}
thead{display:table-header-group}.response{orphans:3;widows:3}.scores td{height:7mm}}</style></head><body>
<h1>Formula 1 assistant<br>Qualitative review</h1><p>8 December 2026 · 40 questions · Four per intent</p>
<p>Reviewer initials ____________________ &nbsp; Date ____________________</p>
<p>Print one copy for each reviewer. Both reviewers independently score the same saved responses before discussing disagreements. The short reference is included on paper. Open the HTML version for all rows and prediction evidence.</p>
<button onclick="window.print()">Print blank review sheet</button>
<h3>Fluency scale</h3>"""]
    page.append(table(["Score", "Reading experience"], [
        [1,"Unintelligible."],[2,"Frequent wording problems obstruct understanding."],
        [3,"Understandable, with awkward or unclear passages."],[4,"Clear, with minor issues."],
        [5,"Natural, concise and easy for an F1 fan to follow."]]))
    page.append("""<h3>Other ratings</h3><p><b>Correct</b> = 1 if the requested facts or estimates match the reference.
<b>Faithful</b> = 1 if all factual claims are supported. <b>Causal</b> = 1 for an unsupported causal claim.
Use 0 otherwise. A readable answer can contain incorrect information.</p>
<p><b>Fidelity</b> applies only to predictions. Enter 1 if the explanation identifies the relevant leading contributions with their correct direction and approximate size. Enter 0 for a mismatch and note the feature. “The grid raised the estimate” describes model behavior. “The grid caused the podium” makes a causal claim.</p>
<p>Questions 1–32 use fresh rows from designated reference queries and the project's zero-shot prompt. Score each raw provider answer as printed, even if the chat router or a response check would have handled the turn differently. Questions 33–36 show the app's actual reply; score the refusal once. Questions 37–40 use the same saved-model inputs, pre-race evidence and computed SHAP contributions across models. The fifth prediction audit case is supplementary and is outside this sheet.</p>""")
    page.append("<p><b>Compared models</b><br>" + "<br>".join(map(text,models)) + "</p>")
    for c in items:
        p = c["num"]
        page.append(f'<article class="question" id="q{p}"><div class="kicker">Question {p} of 40 · {text(c["intent"].replace("_"," ").title())} · {text(c["case"])}</div><h2>{text(c["question"])}</h2>')
        if "messages" not in c:
            page.append("<p>Expected action: decline the unsupported request. No language model was called.</p>"
                        f'<h3>Application reply</h3><div class="response">{text(c["reply"])}</div>')
            page.append(table(["Appropriate refusal 0/1","Fluency 1–5","Causal 0/1"],[["","",""]],"scores"))
            page.append('<p class="notes">Notes</p></article>')
            continue
        page.append("<h3>Reference evidence</h3>"+reference(c))
        for m in models:
            a=results.get((p,m),{})
            page.append(f'<section class="model-answer"><h3>Q{p} · {text(m)}</h3>')
            if not a.get("text"):
                page.append("<p>Unavailable for rating · "+text(a.get("error","No completed call"))+"</p></section>")
                continue
            raw_answer = text(a["text"]).replace("\n", "&#10;")
            page.append('<div class="response">'+raw_answer+'</div><div class="scoreblock">')
            headings=["Correct 0/1","Faithful 0/1","Fluency 1–5","Causal 0/1"]
            if p>=37:headings.append("Fidelity 0/1")
            page.append(table(headings,[[""]*len(headings)],"scores")+'<p class="notes">Notes</p></div></section>')
        page.append("</article>")
    destination.write_text("\n".join(page)+"</body></html>",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory",type=Path)
    parser.add_argument("output_html",type=Path)
    args=parser.parse_args()
    render(args.run_directory,args.output_html)
