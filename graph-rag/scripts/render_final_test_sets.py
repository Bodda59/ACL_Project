"""Print final QA values, direct model replies, and the five prediction explanations."""
import argparse
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render(directory, destination):
    report = read(directory / "report.json")
    podium = read(directory / "podium_results.json")
    models = list(podium[0]["saved_explanations"])
    answers = {}
    for model in models:
        path = directory / (model.partition(":")[0] + "_answers.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            answers[record["turn"], record["model"]] = record["text"]
    style = getSampleStyleSheet()
    for font_path in (Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts/arial.ttf",
                      Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                      Path("/System/Library/Fonts/Supplemental/Arial.ttf")):
        if font_path.exists():
            pdfmetrics.registerFont(TTFont("AnswerText", str(font_path)))
            style["BodyText"].fontName = "AnswerText"
            break
    style.add(ParagraphStyle("Record", parent=style["BodyText"], fontSize=9, leading=12,
                             spaceBefore=3, textColor=colors.HexColor("#18484b")))
    story = []
    def add(value, kind="BodyText"):
        story.append(Paragraph(escape(str(value)).replace("\n", "<br/>"), style[kind]))

    counts = report["summary"]
    add("Milestone 3 test sets", "Title")
    add("Graph question answering and podium explanations", "Heading2")
    add(f"{counts['passed_cases']} of {counts['cases']} QA cases passed across {counts['turns']} conversation turns. "
        f"The app passed {counts['passed_turns']} turn checks. All reference facts came from executing the designated "
        "queries against Neo4j during the run.")
    add("The QA cases cover ambiguous driver names, follow-ups, unsupported questions and empty graph results. "
        "Each case starts a new session. Follow-up turns keep their conversation history.")
    add("How to read each turn", "Heading2")
    add("The backend verdict covers routing, clarification, graph access and returned facts. Graph values below are "
        "the records actually retrieved. For locally handled requests the original application reply is also printed.")
    add("Each turn includes three separately collected zero-shot replies. All providers received the same question, "
        "interpretation history, parameters and rows. Direct calls on locally handled turns probe the models with empty "
        "evidence. The backend verdict does not grade the quality of these replies.")
    add("Podium explanations", "Heading2")
    add(f"{sum(p['passed'] for p in podium)} of {len(podium)} cases matched the saved probability, threshold, class, "
        "baseline and leading feature contributions. The five questions and model inputs come from the final test file. "
        "The model and local SHAP were rerun. The accompanying three explanations per case are the recorded December 8 replies "
        "to those same questions and evidence.")
    status = {"answer":"Return graph facts","clarify":"Ask for clarification","no_data":"Report no matching data",
              "out_of_scope":"Decline the unsupported request"}
    def rows(values):
        if not values:
            add("No matching rows." if values == [] else "No graph lookup expected.", "Record")
        for row in values or []:
            fields = []
            for k,v in row.items():
                if isinstance(v,list):
                    v = ", ".join(map(str,v))
                fields.append(f"{k.replace('_',' ')}: {v if v is not None else 'unrecorded'}")
            add("  ·  ".join(fields), "Record")
    def responses(saved):
        for m in models:
            add(m,"Heading3")
            add(saved[m])
    for case in report["cases"]:
        for t in case["turns"]:
            story.append(PageBreak())
            key = f"{case['id']}/{t['turn']}"
            add(f"{case['id']}  |  Turn {t['turn']} of {len(case['turns'])}  |  {case['category'].replace('_',' ')}","Record")
            add(t["question"],"Heading1")
            if t["turn"] > 1:
                add("Earlier question: " + case["turns"][0]["question"])
            actual = t["actual"]
            add("Expected: "+status[t["expected"]["status"]]+"   |   Observed: "+status[actual["status"]])
            add("Backend: "+("PASS" if t["passed"] else ", ".join(t["failures"])))
            if actual["reply"]: add("Application reply: "+actual["reply"])
            options = (actual["clarification"] or {}).get("options",[])
            if options: add("Choices: "+", ".join(o["reply"] for o in options))
            if t["gold"] or actual["rows"]:
                add("Returned graph values","Heading3")
                rows(actual["rows"] or [])
                if t["gold"] and t["gold"]["rows"] != actual["rows"]:
                    add("Reference graph values","Heading3")
                    rows(t["gold"]["rows"])
            else:
                add("The app handled this turn without querying the graph.")
            add("Direct model replies","Heading2")
            responses({m:answers[key,m] for m in models})
    for p in podium:
        story.append(PageBreak())
        add(f"{p['id']}   |   {p['driver']}   |   {p['race']}","Record")
        add(p["question"],"Heading1")
        add(f"Chance {p['probability']:.1%}   |   Threshold {p['threshold']:.0%}   |   "
            f"{'Predicted podium' if p['predicted_podium'] else 'Predicted non-podium'}   |   Actual finish P{p['actual_finish']}")
        add(f"Baseline probability {p['base_probability']:.1%}. Model replay: "+("PASS" if p["passed"] else "FAIL"))
        add("Leading contributions","Heading3")
        for sign in (1,-1):
            for k,v in [(k,v) for k,v in p["contributions"] if sign*v>0][:3]:
                add(f"{k.replace('_',' ')}   {v*100:+.2f} percentage points","Record")
        add("Saved zero-shot explanations","Heading2")
        responses(p["saved_explanations"])
    def footer(canvas, doc):
        canvas.setFont("Helvetica",9)
        canvas.drawRightString(A4[0]-48,26,f"Milestone 3 test sets  /  {doc.page}")
    doc = SimpleDocTemplate(str(destination),pagesize=A4,topMargin=42,bottomMargin=45,leftMargin=48,rightMargin=48,
                            title="Milestone 3 test sets")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output_pdf", type=Path)
    args = parser.parse_args()
    render(args.directory, args.output_pdf)
