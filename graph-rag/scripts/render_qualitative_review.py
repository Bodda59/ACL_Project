"""Render a frozen qualitative review sheet with editable ratings and download controls."""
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


def score_block(headings, review_id):
    labels = "".join(f"<th>{text(heading)}</th>" for heading in headings)
    cells = []
    for heading in headings:
        values = range(1, 6) if "1–5" in heading else range(0, 2)
        options = '<option value="">Select</option>' + "".join(
            f'<option value="{value}">{value}</option>' for value in values)
        field = text(f"{review_id}::{heading}")
        cells.append(
            f'<td><select class="review-score" data-review-field="{field}" '
            f'aria-label="{text(heading)}">{options}</select></td>')
    notes_key = text(f"{review_id}::notes")
    return (
        f'<div class="scoreblock" data-review-id="{text(review_id)}">'
        f'<table class="scores"><thead><tr>{labels}</tr></thead>'
        f'<tbody><tr>{"".join(cells)}</tr></tbody></table>'
        f'<label class="notes-label">Notes<textarea rows="2" '
        f'data-review-field="{notes_key}" placeholder="Add review notes"></textarea></label>'
        '</div>')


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
.scores th,.scores td{text-align:center}.scores td{height:2.1rem;min-width:6rem}
.review-score{width:100%;padding:.3rem;font:inherit}.notes-label{display:block;margin-top:.5rem;font-weight:600}
.notes-label textarea{display:block;width:100%;min-height:3.4rem;margin-top:.2rem;padding:.4rem;font:inherit;resize:vertical}
.review-meta,.review-actions{display:flex;flex-wrap:wrap;align-items:center;gap:.7rem;margin:.75rem 0}
.review-meta label{display:flex;align-items:center;gap:.35rem}.review-meta input{padding:.35rem;font:inherit}
.review-status{font-size:.85rem;color:#42584e}
pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}button{padding:.5rem 1rem}
@page{size:A4;margin:15mm 16mm 17mm}@media print{body{margin:0;padding:0;max-width:none;font:10pt/1.3 Arial,sans-serif}
button,details{display:none}.question{break-before:page;margin:0;padding:.5rem 0;border-top:0}
h2,h3,.kicker{break-after:avoid}table{font-size:9pt}tr,.scoreblock,.model-answer{break-inside:avoid}
thead{display:table-header-group}.response{orphans:3;widows:3}.scores td{height:7mm}
.notes-label textarea{border:0;border-bottom:1px solid #666;resize:none}.review-actions{display:none}}</style></head><body>
<h1>Formula 1 assistant<br>Qualitative review</h1><p>8 December 2026 · 40 questions · Four per intent</p>
<div class="review-meta"><label>Reviewer initials <input id="reviewer-initials" data-review-field="reviewer-initials" maxlength="24"></label>
<label>Date <input id="review-date" data-review-field="review-date" type="date"></label></div>
<p>Both reviewers independently score the same saved responses before discussing disagreements. Ratings and notes autosave in this browser. Download the completed review before sharing it with another reviewer.</p>
<div class="review-actions"><button type="button" id="download-json">Download review JSON</button>
<button type="button" id="download-csv">Download review CSV</button>
<button type="button" onclick="window.print()">Print / save as PDF</button>
<button type="button" id="clear-review">Clear saved review</button></div>
<p class="review-status" id="review-status" aria-live="polite"></p>
<p class="review-status" id="completion-status" aria-live="polite"></p>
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
        page.append(f'<article class="question" id="q{p}" data-case-id="{text(c["case"])}"><div class="kicker">Question {p} of 40 · {text(c["intent"].replace("_"," ").title())} · {text(c["case"])}</div><h2>{text(c["question"])}</h2>')
        if "messages" not in c:
            page.append("<p>Expected action: decline the unsupported request. No language model was called.</p>"
                        f'<h3>Application reply</h3><div class="response">{text(c["reply"])}</div>')
            page.append(score_block(["Appropriate refusal 0/1","Fluency 1–5","Causal 0/1"],f"q{p}-application"))
            page.append("</article>")
            continue
        page.append("<h3>Reference evidence</h3>"+reference(c))
        for model_index, m in enumerate(models):
            a=results.get((p,m),{})
            page.append(f'<section class="model-answer"><h3>Q{p} · {text(m)}</h3>')
            if not a.get("text"):
                page.append("<p>Unavailable for rating · "+text(a.get("error","No completed call"))+"</p></section>")
                continue
            raw_answer = text(a["text"]).replace("\n", "&#10;")
            page.append('<div class="response">'+raw_answer+'</div>')
            headings=["Correct 0/1","Faithful 0/1","Fluency 1–5","Causal 0/1"]
            if p>=37:headings.append("Fidelity 0/1")
            page.append(score_block(headings, f"q{p}-model-{model_index}")+"</section>")
        page.append("</article>")
    page.append("""<script>
(() => {
  const storageKey = "f1-assistant-qualitative-review-2026-12-08-v1";
  const fields = [...document.querySelectorAll("[data-review-field]")];
  const status = document.getElementById("review-status");
  const completion = document.getElementById("completion-status");
  const reviewer = document.getElementById("reviewer-initials");
  const reviewDate = document.getElementById("review-date");

  function updateCompletion() {
    const blocks = [...document.querySelectorAll(".scoreblock")];
    const complete = blocks.filter(block =>
      [...block.querySelectorAll("select.review-score")].every(score => score.value !== "")
    ).length;
    completion.textContent = `${complete} of ${blocks.length} response sheets fully scored. Notes are optional.`;
  }

  function save() {
    const values = Object.fromEntries(fields.map(field => [field.dataset.reviewField, field.value]));
    try {
      localStorage.setItem(storageKey, JSON.stringify(values));
      status.textContent = "Ratings and notes autosaved in this browser.";
    } catch (error) {
      status.textContent = `Autosave unavailable (${error.message}); download your review to keep it.`;
    }
    updateCompletion();
  }

  try {
    const saved = localStorage.getItem(storageKey);
    if (saved) {
      const values = JSON.parse(saved);
      for (const field of fields) {
        if (Object.hasOwn(values, field.dataset.reviewField)) {
          field.value = values[field.dataset.reviewField];
        }
      }
      status.textContent = "Restored your saved ratings and notes from this browser.";
    } else {
      status.textContent = "Ratings and notes autosave in this browser.";
    }
  } catch (error) {
    status.textContent = `Could not restore a saved review (${error.message}).`;
  }
  updateCompletion();
  for (const field of fields) {
    field.addEventListener("input", save);
    field.addEventListener("change", save);
  }

  function rows() {
    return [...document.querySelectorAll(".scoreblock")].map(block => {
      const article = block.closest(".question");
      const owner = block.closest(".model-answer") || article;
      const ratings = {};
      [...block.querySelectorAll("th")].forEach((heading, index) => {
        const score = block.querySelectorAll("select.review-score")[index];
        ratings[heading.textContent.trim()] = score.value;
      });
      return {
        question_id: article.id,
        case_id: article.dataset.caseId,
        question: article.querySelector("h2")?.textContent.trim() || "",
        response_label: owner.querySelector("h3")?.textContent.trim() || "",
        response: owner.querySelector(".response")?.textContent.trim() || "",
        ratings,
        notes: block.querySelector("textarea")?.value || ""
      };
    });
  }

  const report = () => ({
    title: document.title,
    reviewer_initials: reviewer.value.trim(),
    review_date: reviewDate.value,
    exported_at: new Date().toISOString(),
    reviews: rows()
  });
  const csvCell = value => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const filenamePart = value => String(value || "").trim().replace(/[^a-z0-9_-]+/gi, "-").replace(/^-+|-+$/g, "") || "review";
  function download(content, mime, extension) {
    const data = report();
    const datePart = data.review_date || new Date().toISOString().slice(0, 10);
    const name = `f1-qualitative-review-${filenamePart(data.reviewer_initials)}-${datePart}.${extension}`;
    const url = URL.createObjectURL(new Blob([content], {type: mime}));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  document.getElementById("download-json").addEventListener("click", () => {
    download(JSON.stringify(report(), null, 2), "application/json;charset=utf-8", "json");
  });
  document.getElementById("download-csv").addEventListener("click", () => {
    const entries = rows();
    const metrics = [...new Set(entries.flatMap(entry => Object.keys(entry.ratings)))];
    const headers = ["reviewer_initials", "review_date", "question_id", "case_id", "question",
      "response_label", "response", ...metrics, "notes"];
    const metadata = report();
    const lines = [headers, ...entries.map(entry => [
      metadata.reviewer_initials, metadata.review_date, entry.question_id, entry.case_id,
      entry.question, entry.response_label, entry.response,
      ...metrics.map(metric => entry.ratings[metric] || ""), entry.notes
    ])].map(row => row.map(csvCell).join(","));
    download("\\uFEFF" + lines.join("\\r\\n"), "text/csv;charset=utf-8", "csv");
  });
  document.getElementById("clear-review").addEventListener("click", () => {
    if (!confirm("Clear all ratings and notes saved in this browser?")) return;
    for (const field of fields) field.value = "";
    save();
  });
})();
</script>""")
    destination.write_text("\n".join(page)+"</body></html>",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory",type=Path)
    parser.add_argument("output_html",type=Path)
    args=parser.parse_args()
    render(args.run_directory,args.output_html)
