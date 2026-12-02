"""
Apex F1 assistant - Streamlit interface (Milestone 3, Section 5).

Two views:
  * Chat        - grounded Q&A, two-model comparison, retrieval trace, entity cache
  * Prediction  - pre-race features -> podium probability, SHAP/LIME plot, LLM explanation

"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, replace

from acl_ms3 import podium
from acl_ms3.llm.providers import available_models
from acl_ms3.understanding.session import Session
from acl_ms3.retrieval.neo4j_client import GraphClient
from neo4j.exceptions import DriverError, Neo4jError

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Apex · F1 assistant", page_icon="🏁", layout="wide")

# Newer Streamlit replaced use_container_width with width="stretch"; support both.
_ver = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
STRETCH = {"width": "stretch"} if _ver >= (1, 50) else {"use_container_width": True}

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
BG, SURFACE, SURFACE_2, BORDER = "#0f141b", "#161d27", "#1c2531", "#273243"
TEXT, MUTED = "#e7ecf2", "#8f9db0"
ACCENT, GOOD, BAD, WARN = "#6ea8fe", "#34d399", "#f87171", "#fbbf24"

NODE_COLORS = {
    "Driver": "#6ea8fe", "Constructor": "#c4a1ff", "Race": "#fbbf24",
    "Circuit": "#34d399", "Season": "#f9a8d4", "Result": "#8f9db0",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stButton button, input, textarea {{ font-family:'IBM Plex Sans', sans-serif; }}
.stApp {{ background:{BG}; color:{TEXT}; }}
header[data-testid="stHeader"] {{ background:transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
.block-container {{ max-width:1280px; padding:2.2rem 2.5rem 6rem; }}
section[data-testid="stSidebar"] {{ background:{SURFACE}; border-right:1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding:1.6rem 1.2rem; }}
h1, h2, h3 {{ letter-spacing:-.02em; color:{TEXT}; }}
h1 {{ font-size:2rem !important; font-weight:700 !important; margin:0 !important; padding:0 !important; }}
h3 {{ font-size:1.05rem !important; font-weight:600 !important; }}

.page-title {{ margin-bottom:1.4rem; }}
.page-sub {{ color:{MUTED}; font-size:.95rem; margin-top:.35rem; }}
.brand {{ font-size:1.15rem; font-weight:700; letter-spacing:-.01em; }}
.brand b {{ color:{ACCENT}; font-weight:700; }}
.brand-sub {{ color:{MUTED}; font-size:.8rem; margin-top:2px; }}
.side-label {{ color:{MUTED}; font-size:.78rem; font-weight:600; margin:1.1rem 0 .4rem; }}

.status-row {{ display:flex; align-items:center; gap:.55rem; font-size:.85rem; padding:.28rem 0; color:{TEXT}; }}
.dot {{ width:8px; height:8px; border-radius:50%; background:{WARN}; flex:none; }}
.dot.on {{ background:{GOOD}; }}
.status-row span.state {{ margin-left:auto; color:{MUTED}; font-size:.78rem; }}

.cache-grid {{ display:grid; grid-template-columns:repeat(6, 1fr); gap:.6rem; }}
.cache-cell {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:10px; padding:.65rem .8rem; min-width:0; }}
.cache-cell .k {{ color:{MUTED}; font-size:.74rem; font-weight:500; }}
.cache-cell .v {{ font-size:.95rem; font-weight:600; margin-top:.2rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.cache-cell .v.empty {{ color:#56647a; font-weight:400; }}
.cache-cell .t {{ font-size:.7rem; margin-top:.15rem; min-height:1em; }}
.cache-cell.changed {{ border-color:{ACCENT}; }}
.cache-cell.changed .t {{ color:{ACCENT}; }}
.cache-cell.reused {{ border-color:{GOOD}; }}
.cache-cell.reused .t {{ color:{GOOD}; }}
.cache-cell.intent .v {{ color:{ACCENT}; }}
@media (max-width:900px) {{ .cache-grid {{ grid-template-columns:repeat(2, 1fr); }} .block-container {{ padding:1.2rem; }} }}

.chip {{ display:inline-block; font-size:.74rem; padding:.12rem .55rem; border-radius:999px; border:1px solid {BORDER}; color:{MUTED}; margin:0 .35rem .35rem 0; }}
.chip.accent {{ color:{ACCENT}; border-color:#2f4a73; background:#14233a; }}
.chip.good {{ color:{GOOD}; border-color:#1f5d49; background:#12302a; }}
.chip.demo {{ color:{WARN}; border-color:#6b5316; background:#2a2310; }}

.model-head {{ display:flex; align-items:center; gap:.5rem; margin-bottom:.5rem; }}
.model-id {{ font-family:'IBM Plex Mono', monospace; font-size:.8rem; color:{ACCENT}; background:#14233a; border:1px solid #2f4a73; padding:.15rem .5rem; border-radius:6px; }}
.answer-box {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:12px; padding:1rem 1.1rem; font-size:.97rem; line-height:1.55; min-height:96px; }}
.answer-meta {{ color:{MUTED}; font-size:.76rem; margin-top:.45rem; font-family:'IBM Plex Mono', monospace; }}
.answer-meta.err {{ color:{BAD}; }}
.refusal {{ border-left:3px solid {MUTED}; background:{SURFACE}; border-radius:0 10px 10px 0; padding:.8rem 1rem; }}
.clarify {{ border-left:3px solid {WARN}; background:{SURFACE}; border-radius:0 10px 10px 0; padding:.8rem 1rem; }}

.result-card {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:14px; padding:1.3rem 1.4rem; }}
.result-label {{ color:{MUTED}; font-size:.8rem; }}
.result-prob {{ font-size:3rem; font-weight:700; letter-spacing:-.03em; line-height:1.1; font-family:'IBM Plex Mono', monospace; }}
.badge {{ display:inline-block; font-weight:600; font-size:.85rem; padding:.25rem .75rem; border-radius:999px; }}
.badge.yes {{ background:#12302a; color:{GOOD}; border:1px solid #1f5d49; }}
.badge.no {{ background:#3a1a1c; color:{BAD}; border:1px solid #6b2a2e; }}
.bar {{ height:8px; background:{SURFACE_2}; border-radius:99px; margin:.9rem 0 .4rem; position:relative; overflow:visible; }}
.bar > i {{ display:block; height:100%; border-radius:99px; background:{ACCENT}; }}
.bar > u {{ position:absolute; top:-4px; width:2px; height:16px; background:{TEXT}; }}
.empty-state {{ border:1px dashed {BORDER}; border-radius:14px; padding:2rem 1.4rem; text-align:center; color:{MUTED}; }}
.empty-state b {{ color:{TEXT}; display:block; margin-bottom:.3rem; font-size:1rem; }}
.note {{ color:{MUTED}; font-size:.82rem; }}

div[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:{BORDER} !important; border-radius:14px !important; background:{SURFACE}; }}
.stButton button, .stDownloadButton button {{ border-radius:8px; font-weight:600; border:1px solid {BORDER}; }}
.stButton button[kind="primary"] {{ background:{ACCENT}; color:#0b1220; border-color:{ACCENT}; }}
.stButton button[kind="primary"]:hover {{ filter:brightness(1.08); }}
div[data-testid="stChatMessage"] {{ background:transparent; padding:.4rem 0; }}
div[data-testid="stExpander"] {{ border:1px solid {BORDER}; border-radius:10px; background:{SURFACE}; }}
button[data-baseweb="tab"] {{ color:{MUTED}; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color:{TEXT}; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Configuration (edit these)
# ---------------------------------------------------------------------------
# Models the user can pick from. Put the ids of the models you compared.
MODEL_OPTIONS = available_models() or ["groq:openai/gpt-oss-120b", "gemini:gemini-3.5-flash-lite"]

INTENT_LABELS = {
    "driver_performance": "Driver performance",
    "constructor_performance": "Constructor performance",
    "head_to_head": "Head-to-head",
    "race_circuit_facts": "Race and circuit facts",
    "qualifying_grid": "Qualifying and grid",
    "pit_stops": "Pit stops and strategy",
    "season_history": "Season and history",
    "podium_prediction": "Podium prediction",
    "out_of_scope": "Out of scope",
}

ENTITY_SLOTS = [
    ("driver", "Driver"), ("constructor", "Constructor"), ("circuit", "Circuit"),
    ("race", "Race"), ("season", "Season"),
]

EXAMPLE_QUESTIONS = [
    "How many podiums did Leclerc get in 2022?",
    "Who won the 2019 German Grand Prix?",
    "Which drivers changed teams between 2020 and 2021?",
    "Predict Norris at the 2024 Miami Grand Prix",
]


@dataclass(frozen=True)
class Feature:
    key: str
    label: str
    low: float
    high: float
    help: str
    default: int          # shown (in gray) when a chat message did not supply it
    unit: str = ""
    kind: str = "int"     # int/float number box or binary flag


# Valid ranges: adjust/justify them from your Milestone 1 data.
FEATURES: dict[str, list[Feature]] = {
    "Starting grid": [
        Feature("grid", "Adjusted grid slot", 1, 40, "Position used by the Milestone 1 model. A recorded 0 is shifted behind the numbered slots.", 10, "position"),
        Feature("no_grid_slot", "No numbered grid slot", 0, 1, "Yes when the entry had no numbered grid position.", 0, kind="flag"),
    ],
    "Championship standings": [
        Feature("driver_standing_before", "Driver standing before race", 1, 100, "Championship rank before this race.", 10, "rank"),
        Feature("constructor_standing_before", "Constructor standing before race", 1, 100, "Team championship rank before this race.", 5, "rank"),
        Feature("driver_unranked", "Driver unranked", 0, 1, "Yes when the driver had no recorded standing yet.", 0, kind="flag"),
        Feature("constructor_unranked", "Constructor unranked", 0, 1, "Yes when the constructor had no recorded standing yet.", 0, kind="flag"),
        Feature("driver_gp_points_before", "Driver points before race", 0, 500, "Points earned in earlier Grands Prix this season, excluding sprints.", 0, "points", "float"),
    ],
    "Recent form": [
        Feature("driver_podium_last5", "Driver podium rate, last 5 races", 0, 1, "Share of earlier appearances ending on the podium. Enter 0.4 for two in five.", 0, "fraction", "float"),
        Feature("constructor_podium_last5", "Constructor podium rate, last 5 races", 0, 1, "Average of the team’s podium shares across its previous five recorded races.", 0, "fraction", "float"),
    ],
    "Experience and age": [
        Feature("driver_age", "Driver age", 15, 100, "Age in years on race day.", 27, "years", "float"),
        Feature("driver_prior_appearances", "Prior driver appearances", 0, 1000, "Recorded race appearances before this race.", 50, "races"),
        Feature("constructor_prior_recorded_races", "Prior constructor races", 0, 10000, "Recorded constructor races before this race.", 300, "races"),
    ],
    "Race context": [
        Feature("is_home", "Home race", 0, 1, "Yes when the race is in the driver's home country.", 0, kind="flag"),
        Feature("year", "Season year", 1950, 2024, "The Milestone 1 dataset covers seasons 1950 to 2024.", 2024, "year"),
    ],
}
ALL_FEATURES = [f for fs in FEATURES.values() for f in fs]
FEATURE_BY_KEY = {f.key: f for f in ALL_FEATURES}

# Widget-state keys that must survive switching between the two views.
PERSISTENT_PREFIXES = ("feat_", "pred_", "model_", "opt_", "view")


# ---------------------------------------------------------------------------
# INTEGRATION POINTS - connect your backend here
# ---------------------------------------------------------------------------
@st.cache_resource
def live_graph():
    return GraphClient()


@st.cache_resource
def live_pipeline():
    from acl_ms3.pipeline import Pipeline
    return Pipeline(graph=live_graph())


@st.cache_resource
def saved_model(directory):
    return podium.PodiumModel(directory)


def pipeline_handle(message, cache, model_ids):
    pipeline = live_pipeline()
    session = st.session_state.setdefault("chat_session", Session())
    turn = pipeline.handle(message, session, models=model_ids)
    if turn.status == "prediction":
        slots = turn.entities
        race = pipeline.gaz.races.get(turn.prediction["race_id"], {})
        fields = {}
        if "year" in slots:
            fields["year"] = slots["year"]["value"]
        if turn.prediction["grid"] is not None:
            fields["grid"] = turn.prediction["grid"]
        return {"type": "predict", "text": "Review the pre-race features and press Predict.",
                "prefill": {"driver": slots.get("driver_id", {}).get("label", ""),
                            "grand_prix": race.get("name", slots.get("gp_name", {}).get("label", "")),
                            "features": fields}}
    if turn.status not in ("answer", "no_data"):
        kind = {"out_of_scope": "refusal", "unsupported": "refusal"}.get(turn.status, turn.status)
        return {"type": kind, "text": turn.reply}
    keys = {"driver_id": "driver", "constructor_id": "constructor", "circuit_id": "circuit",
            "year": "season", "gp_name": "race"}
    return {"type": "answer", "intent": turn.intent, "rows": turn.rows, "graph": turn.graph,
            "template": turn.template_id, "cypher": turn.cypher, "params": turn.params,
            "entities": {k: e["label"] for k, e in turn.entities.items()},
            "cache": {keys[k]: e["label"] for k, e in turn.cache["slots"].items() if k in keys},
            "changed": [keys[k] for k, e in turn.entities.items() if k in keys and e["source"] != "cache"],
            "reused": [keys[k] for k, e in turn.entities.items() if k in keys and e["source"] == "cache"],
            "answers": {a["model"]: dict(a, latency=a["latency_s"], tokens_in=a["input_tokens"],
                                         tokens_out=a["output_tokens"]) for a in turn.answers}}


def pipeline_predict(values, driver, grand_prix, model_id):
    model = saved_model(podium.artifact_path())
    try:
        graph = live_graph()
    except RuntimeError:
        graph = None
    return podium.explain_prediction(model, values, driver, grand_prix, model_id, graph)


# ---------------------------------------------------------------------------
# Demo data (UI preview only; delete when the backend is connected)
# ---------------------------------------------------------------------------
DEMO_DRIVERS = {"hamilton": "Lewis Hamilton", "leclerc": "Charles Leclerc",
                "verstappen": "Max Verstappen", "norris": "Lando Norris"}
DEMO_STATS = {  # (surname, year): (wins, podiums, points)
    ("hamilton", "2019"): (11, 17, 413), ("leclerc", "2022"): (3, 11, 308),
    ("verstappen", "2022"): (15, 17, 454), ("norris", "2024"): (4, 15, 374),
}
DEMO_GPS = {"miami": "Miami Grand Prix", "monza": "Italian Grand Prix",
            "silverstone": "British Grand Prix", "monaco": "Monaco Grand Prix"}
F1_WORDS = ["podium", "win", "points", "race", "grand prix", "pit", "grid", "pole", "qualifying",
            "season", "constructor", "team", "lap", "champion", "finish", "reliab"]
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")


def demo_handle(message: str, cache: dict, model_ids: list[str]) -> dict:
    low = message.lower()
    drivers = [v for k, v in DEMO_DRIVERS.items() if k in low]
    years = YEAR_RE.findall(message)

    if "schumacher" in low and not any(n in low for n in ("michael", "mick", "ralf")):
        return {"type": "clarify",
                "text": "More than one driver matches “Schumacher”: Michael, Ralf or Mick. Which one do you mean?"}

    if re.search(r"\bpredict|podium chance|chance of (a )?podium", low):
        if not drivers:
            return {"type": "clarify", "text": "Which driver should I predict?"}
        gp = next((v for k, v in DEMO_GPS.items() if k in low), "")
        feats = {}
        if years:
            feats["year"] = int(years[-1])
        m = re.search(r"grid (?:slot )?(?:p)?(\d+)|from p(\d+)|\bp(\d+)\b", low)
        if m:
            feats["grid"] = int(next(g for g in m.groups() if g))
        return {"type": "predict",
                "text": f"I'll set up a podium prediction for **{drivers[0]}**"
                        f"{' at the ' + gp if gp else ''}. Fields I couldn't read from your message "
                        "use default values, shown in gray. Edit anything, then press Predict.",
                "intent": "podium_prediction", "entities": {"driver": drivers[0], "race": gp},
                "prefill": {"driver": drivers[0], "grand_prix": gp, "features": feats}}

    in_domain = bool(drivers) or any(w in low for w in F1_WORDS) or (bool(years) and bool(cache))
    if not in_domain:
        return {"type": "refusal",
                "text": "I don't have the knowledge to answer that. I can only answer Formula 1 questions the knowledge graph covers."}

    new_cache, changed = dict(cache), []
    if drivers:
        new_cache["driver"] = drivers[0]; changed.append("driver")
    if years:
        new_cache["season"] = years[-1]; changed.append("season")
    missing = [s for s in ("driver", "season") if s not in new_cache]
    if missing:
        return {"type": "clarify", "text": f"Which {missing[0]} do you mean?"}
    reused = [s for s in ("driver", "season") if s not in changed]

    driver, season = new_cache["driver"], new_cache["season"]
    surname = driver.split()[-1].lower()
    stats = DEMO_STATS.get((surname, season))
    rows = [{"driver": driver, "season": int(season), "wins": stats[0], "podiums": stats[1], "points": stats[2]}] if stats else []

    graph = None
    if rows:
        graph = {
            "nodes": [
                {"id": "d", "label": "Driver", "name": driver},
                {"id": "s", "label": "Season", "name": season},
                {"id": "ra1", "label": "Race", "name": f"Round 1, {season}"},
                {"id": "ra2", "label": "Race", "name": f"Round 2, {season}"},
                {"id": "re1", "label": "Result", "name": "Result P1"},
                {"id": "re2", "label": "Result", "name": "Result P3"},
            ],
            "edges": [
                {"source": "re1", "type": "BY_DRIVER", "target": "d"},
                {"source": "re2", "type": "BY_DRIVER", "target": "d"},
                {"source": "re1", "type": "IN_RACE", "target": "ra1"},
                {"source": "re2", "type": "IN_RACE", "target": "ra2"},
                {"source": "ra1", "type": "IN_SEASON", "target": "s"},
                {"source": "ra2", "type": "IN_SEASON", "target": "s"},
            ],
        }
    fallback = (f"{driver} in {season}: {stats[0]} wins, {stats[1]} podiums, {stats[2]} points."
                if stats else "The knowledge graph has no data for that question.")
    answers = {}
    for i, mid in enumerate(model_ids):
        if not stats:
            break
        failed = bool(st.session_state.get("opt_fail")) and i == 1
        text = (f"{driver} won {stats[0]} races and finished on the podium {stats[1]} times in {season}, "
                f"scoring {stats[2]} points. These figures cover the {season} season only."
                if i == 0 else
                f"In {season}, {driver} took {stats[0]} wins and {stats[1]} podiums and ended with {stats[2]} points (single-season figures).")
        answers[mid] = {"text": fallback if failed else text, "error": failed,
                        "latency": 0.6 + 0.4 * i, "tokens_in": 280 + 20 * i, "tokens_out": 38 + 6 * i}
    return {
        "type": "answer", "intent": "driver_performance",
        "entities": {"driver": driver, "season": season}, "cache": new_cache,
        "changed": changed, "reused": reused, "template": "driver_season_summary",
        "cypher": ("MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:IN_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)\n"
                   "WHERE d.surname = $surname AND s.year = $season\n"
                   "RETURN d.name AS driver, s.year AS season,\n"
                   "       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,\n"
                   "       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,\n"
                   "       sum(res.points) AS points\n"
                   "LIMIT 1"),
        "params": {"surname": driver.split()[-1], "season": int(season)},
        "rows": rows, "scalar": None, "graph": graph, "fallback_text": fallback, "answers": answers,
    }


def demo_predict(values: dict, driver: str, grand_prix: str, model_id: str) -> dict:
    v = values
    contrib = {
        "Adjusted grid slot": (10 - v["grid"]) * 0.012,
        "Driver standing before race": (8 - v["driver_standing_before"]) * 0.008,
        "Constructor standing before race": (6 - v["constructor_standing_before"]) * 0.008,
        "Driver podium rate, last 5 races": (v["driver_podium_last5"] - 0.2) * 0.03,
        "Constructor podium rate, last 5 races": (v["constructor_podium_last5"] - 0.2) * 0.01,
        "Prior driver appearances": min(v["driver_prior_appearances"], 200) / 200 * 0.03 - 0.01,
    }
    prob = max(0.02, min(0.97, 0.25 + sum(contrib.values())))
    top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:6]
    ups = [k for k, c in top if c > 0][:2]
    downs = [k for k, c in top if c < 0][:2]
    text = (f"The model puts {driver or 'this driver'}'s podium chance at about {prob:.0%}. "
            f"It leans most on {', '.join(ups) or 'no feature in particular'} to push that up"
            f"{' and on ' + ', '.join(downs) + ' to pull it down' if downs else ''}. "
            "These contributions show what the model relies on; they are not causes of a podium. (Demo text.)")
    return {"probability": prob, "threshold": 0.45, "predicted_podium": prob >= 0.45,
            "actual_finish": None, "contributions": top, "plot": None, "explanation": text,
            "explanation_model": model_id, "explanation_error": False,
            "graph_facts": ["Demo fact: replace with pre-race graph facts from your Cypher templates."]}


def run_chat(message: str) -> dict:
    ss = st.session_state
    models = [ss.model_a, ss.model_b]
    if ss.opt_demo:
        return demo_handle(message, ss.cache, models)
    return pipeline_handle(message, ss.cache, models)


def run_predict(values: dict, driver: str, gp: str) -> dict:
    ss = st.session_state
    if ss.opt_demo:
        return demo_predict(values, driver, gp, ss.model_a)
    return pipeline_predict(values, driver, gp, ss.model_a)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def init_state() -> None:
    ss = st.session_state
    for key, val in {
        "messages": [], "cache": {}, "last_intent": "", "last_changed": [], "last_reused": [],
        "pred_result": None, "pred_errors": [], "pred_source": "manual", "defaulted": set(),
        "queued": None, "opt_demo": True, "opt_fail": False,
        "model_a": MODEL_OPTIONS[0], "model_b": MODEL_OPTIONS[min(1, len(MODEL_OPTIONS) - 1)],
        "view": "Chat",
    }.items():
        ss.setdefault(key, val)
    # Streamlit drops widget state when a widget is not drawn; re-assigning keeps it across views.
    for key in list(ss.keys()):
        if key.startswith(PERSISTENT_PREFIXES):
            ss[key] = ss[key]
    if ss.get("pending_view"):
        ss["view"] = ss.pop("pending_view")


def esc(x) -> str:
    return html.escape(str(x))


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown('<div class="brand">Apex<b>.</b></div><div class="brand-sub">Formula 1 graph-RAG assistant</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="side-label">View</div>', unsafe_allow_html=True)
        st.radio("View", ["Chat", "Podium prediction"], key="view", label_visibility="collapsed")

        st.markdown('<div class="side-label">Compare two language models</div>', unsafe_allow_html=True)
        st.selectbox("Model A", MODEL_OPTIONS, key="model_a")
        st.selectbox("Model B", MODEL_OPTIONS, key="model_b")
        if ss.model_a == ss.model_b:
            st.caption("Pick two different models to compare.")
        st.caption("The prediction explanation uses Model A.")

        st.markdown('<div class="side-label">Connections</div>', unsafe_allow_html=True)
        demo = ss.opt_demo
        for name in ("Knowledge graph", "Podium model", "Language models"):
            cls, label = ("on", "Demo data") if demo else ("", "Live mode")
            st.markdown(f'<div class="status-row"><div class="dot {cls}"></div>{name}<span class="state">{label}</span></div>',
                        unsafe_allow_html=True)

        st.markdown('<div class="side-label">Preview</div>', unsafe_allow_html=True)
        st.toggle("Use demo data", key="opt_demo", on_change=reset_prediction, help="Shows the interface with made-up answers. Turn off once the backend is connected.")
        if ss.opt_demo:
            st.toggle("Simulate an API failure in Model B", key="opt_fail")
        if st.button("Clear conversation", **STRETCH):
            ss.pop("chat_session", None)
            ss.messages, ss.cache = [], {}
            ss.last_intent, ss.last_changed, ss.last_reused = "", [], []
            st.rerun()


# ---------------------------------------------------------------------------
# Chat view
# ---------------------------------------------------------------------------
def page_title(title: str, sub: str) -> None:
    st.markdown(f'<div class="page-title"><h1>{esc(title)}</h1><div class="page-sub">{esc(sub)}</div></div>',
                unsafe_allow_html=True)


def render_cache_strip() -> None:
    ss = st.session_state
    cells = []
    for slot, label in ENTITY_SLOTS:
        val = ss.cache.get(slot)
        cls, tag = "", ""
        if slot in ss.last_changed:
            cls, tag = "changed", "updated this turn"
        elif slot in ss.last_reused:
            cls, tag = "reused", "reused from cache"
        vcls = "v" if val else "v empty"
        cells.append(f'<div class="cache-cell {cls}"><div class="k">{label}</div>'
                     f'<div class="{vcls}" title="{esc(val or "")}">{esc(val) if val else "Not set"}</div><div class="t">{tag}</div></div>')
    intent = INTENT_LABELS.get(ss.last_intent, ss.last_intent) or "None yet"
    cells.append(f'<div class="cache-cell intent"><div class="k">Last intent</div>'
                 f'<div class="v" title="{esc(intent)}">{esc(intent)}</div><div class="t"></div></div>')
    st.markdown('<div class="side-label" style="margin-top:0">Session entity cache</div>'
                f'<div class="cache-grid">{"".join(cells)}</div>'
                '<div class="note" style="margin:.5rem 0 1.2rem">A follow-up such as “And in 2020?” keeps these values and replaces only the one it names.</div>',
                unsafe_allow_html=True)


def graph_to_dot(graph: dict) -> str:
    lines = ['digraph G {', 'rankdir=LR; bgcolor="transparent";',
             f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fontcolor="#0b1220", color="transparent"];',
             f'edge [color="{MUTED}", fontcolor="{MUTED}", fontname="Helvetica", fontsize=9];']
    for n in graph["nodes"]:
        color = NODE_COLORS.get(n["label"], MUTED)
        name = str(n.get("name", n.get("caption", ""))).replace('"', "'")
        lines.append(f'"{n["id"]}" [label="{n["label"]}\\n{name}", fillcolor="{color}"];')
    for e in graph["edges"]:
        lines.append(f'"{e["source"]}" -> "{e["target"]}" [label="{e["type"]}"];')
    lines.append("}")
    return "\n".join(lines)


def render_trace(r: dict) -> None:
    """Retrieval trace: intent, entities, subgraph or value, Cypher + parameters, raw results."""
    graph = r.get("graph")
    with st.expander("Retrieval trace", expanded=False):
        tabs = st.tabs(["Intent and entities", "Subgraph" if graph else "Value", "Cypher", "Raw results"])
        with tabs[0]:
            st.markdown(f"**Intent:** {INTENT_LABELS.get(r.get('intent'), r.get('intent', '-'))}")
            if r.get("template"):
                st.markdown(f"**Template:** `{r['template']}`")
            st.markdown("**Entities**")
            ents = r.get("entities") or {}
            if ents:
                st.dataframe(pd.DataFrame({"Entity": list(ents), "Value": [str(v) for v in ents.values()]}),
                             hide_index=True, **STRETCH)
            else:
                st.caption("No entities extracted.")
        with tabs[1]:
            if graph:
                st.graphviz_chart(graph_to_dot(graph), **STRETCH)
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Nodes**")
                    st.dataframe(pd.DataFrame(graph["nodes"]), hide_index=True, **STRETCH)
                with c2:
                    st.markdown("**Edges**")
                    st.dataframe(pd.DataFrame(graph["edges"]), hide_index=True, **STRETCH)
                labels = {n["id"]: n["label"] for n in graph["nodes"]}
                statements = sorted({f"({labels.get(e['source'], '?')})-[:{e['type']}]->({labels.get(e['target'], '?')})"
                                     for e in graph["edges"]})
                st.markdown("**Relationship statements**")
                st.code("\n".join(statements), language="text")
            else:
                st.markdown("**Returned value**")
                rows = r.get("rows") or []
                st.code(str(r.get("scalar") if r.get("scalar") is not None else (rows[0] if rows else "No value returned")),
                        language="text")
        with tabs[2]:
            st.markdown("**Query**")
            st.code(r.get("cypher", ""), language="cypher")
            st.markdown("**Parameters**")
            st.json(r.get("params") or {})
        with tabs[3]:
            rows = r.get("rows") or []
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
            else:
                st.caption("The query returned no rows.")


def render_answer_columns(r: dict) -> None:
    answers = r.get("answers") or {}
    if not answers:
        return
    cols = st.columns(len(answers))
    for col, (mid, a) in zip(cols, answers.items()):
        with col:
            st.markdown(f'<div class="model-head"><span class="model-id">{esc(mid)}</span></div>', unsafe_allow_html=True)
            text = a.get("text") or r.get("fallback_text", "")
            st.markdown(f'<div class="answer-box">{esc(text)}</div>', unsafe_allow_html=True)
            if a.get("error"):
                st.markdown('<div class="answer-meta err">API connection error</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="answer-meta">{a.get("latency", 0):.1f}s · {a.get("tokens_in", 0)} in · {a.get("tokens_out", 0)} out</div>',
                            unsafe_allow_html=True)


def render_assistant(idx: int, m: dict) -> None:
    kind = m.get("type")
    if kind == "answer":
        chips = f'<span class="chip accent">{esc(INTENT_LABELS.get(m.get("intent"), m.get("intent", "")))}</span>'
        for slot in m.get("reused") or []:
            chips += f'<span class="chip good">reused {esc(slot)} from cache</span>'
        for slot in m.get("changed") or []:
            chips += f'<span class="chip">{esc(slot)} updated</span>'
        if st.session_state.opt_demo:
            chips += '<span class="chip demo">demo data</span>'
        st.markdown(chips, unsafe_allow_html=True)
        if m.get("rows"):
            render_answer_columns(m)
        else:
            st.markdown('<div class="clarify">The knowledge graph has no data for that question.</div>', unsafe_allow_html=True)
        render_trace(m)
    elif kind == "clarify":
        st.markdown(f'<div class="clarify">{esc(m["text"])}</div>', unsafe_allow_html=True)
    elif kind == "refusal":
        st.markdown(f'<div class="refusal">{esc(m["text"])}</div>', unsafe_allow_html=True)
    elif kind == "predict":
        st.markdown(m["text"])
        if st.button("Open prediction view", key=f"open_pred_{idx}"):
            st.session_state.prefill = m.get("prefill") or {}
            st.session_state.pending_view = "Podium prediction"
            st.rerun()
    else:
        st.warning(m.get("text", "Something went wrong."))


def apply_response(resp: dict) -> None:
    ss = st.session_state
    if resp.get("type") == "answer":
        if resp.get("cache") is not None:
            ss.cache = resp["cache"]
        ss.last_intent = resp.get("intent", ss.last_intent)
        ss.last_changed, ss.last_reused = resp.get("changed") or [], resp.get("reused") or []
    # clarifications and refusals leave the cache untouched
    if resp.get("type") == "predict":
        ss.last_intent = "podium_prediction"
        ss.prefill = resp.get("prefill") or {}
        ss.pending_view = "Podium prediction"


def render_chat() -> None:
    ss = st.session_state
    page_title("Race assistant", "Ask about drivers, teams, circuits, races and seasons. Answers come only from the knowledge graph.")
    render_cache_strip()

    if not ss.messages:
        st.markdown('<div class="empty-state"><b>Start with a question</b>Try one of these.</div>', unsafe_allow_html=True)
        cols = st.columns(len(EXAMPLE_QUESTIONS))
        for i, (col, q) in enumerate(zip(cols, EXAMPLE_QUESTIONS)):
            if col.button(q, key=f"ex_{i}", **STRETCH):
                ss.queued = q
                st.rerun()

    for i, m in enumerate(ss.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["text"])
            else:
                render_assistant(i, m)

    prompt = st.chat_input("Ask a Formula 1 question")
    if ss.queued:
        prompt, ss.queued = ss.queued, None
    if prompt:
        ss.messages.append({"role": "user", "text": prompt})
        try:
            with st.spinner("Searching the knowledge graph…"):
                resp = run_chat(prompt)
        except (FileNotFoundError, RuntimeError, DriverError, Neo4jError):
            resp = {"type": "error", "text": "Live chat needs the team’s Neo4j connection and gazetteer files."}
        ss.messages.append({"role": "assistant", **resp})
        apply_response(resp)
        st.rerun()


# ---------------------------------------------------------------------------
# Prediction view
# ---------------------------------------------------------------------------
def mark_edited(key: str = "") -> None:
    ss = st.session_state
    ss.defaulted.discard(key)
    ss.pred_result, ss.pred_errors = None, []


def reset_prediction() -> None:
    ss = st.session_state
    for f in ALL_FEATURES:
        ss.pop(f"feat_{f.key}", None)
    ss.pred_driver, ss.pred_gp = "", ""
    ss.defaulted, ss.pred_result, ss.pred_errors, ss.pred_source = set(), None, [], "manual"


def apply_prefill() -> None:
    ss = st.session_state
    pf = ss.pop("prefill", None)
    if pf is None:
        return
    supplied = pf.get("features") or {}
    ss.pred_driver, ss.pred_gp = pf.get("driver", ""), pf.get("grand_prix", "")
    record = None
    if not ss.opt_demo and "year" in supplied:
        record = saved_model(podium.artifact_path()).find_record(ss.pred_driver, ss.pred_gp, supplied["year"])
    for f in ALL_FEATURES:
        default = record[f.key] if record is not None and pd.notna(record[f.key]) else f.default
        value = supplied.get(f.key, default)
        ss[f"feat_{f.key}"] = (float if f.kind == "float" else int)(value)
    ss.defaulted = {f.key for f in ALL_FEATURES if f.key not in supplied}
    ss.pred_source, ss.pred_result, ss.pred_errors = "chat", None, []


def render_feature_input(f: Feature) -> None:
    key = f"feat_{f.key}"
    unit = f" ({f.unit})" if f.unit else ""
    help_text = f"{f.help} Valid range: {f.low:g} to {f.high:g}." if f.kind != "flag" else f.help
    if f.kind == "flag":
        kw = {} if key in st.session_state else {"index": None}
        st.selectbox(f.label, [0, 1], format_func=lambda v: "Yes" if v else "No", key=key, help=help_text,
                     placeholder="Choose Yes or No", on_change=mark_edited, args=(f.key,), **kw)
    else:
        kw = {} if key in st.session_state else {"value": None}
        st.number_input(f"{f.label}{unit}", step=0.01 if f.kind == "float" else 1, format="%.6f" if f.kind == "float" else "%d", key=key, help=help_text,
                        placeholder=f"{f.low} to {f.high}", on_change=mark_edited, args=(f.key,), **kw)


def validate(values: dict, driver: str) -> list[str]:
    return podium.input_errors(values, {f.key: (f.low, f.high) for f in ALL_FEATURES},
                               labels={f.key: f.label for f in ALL_FEATURES},
                               flags={f.key for f in ALL_FEATURES if f.kind == "flag"})


def render_result_card(res: dict) -> None:
    p, t = res["probability"], res["threshold"]
    yes = res["predicted_podium"]
    actual = res.get("actual_finish")
    actual_txt = esc(actual) if actual else "Not available for this race"
    st.markdown(f"""
<div class="result-card">
  <div class="result-label">Podium probability</div>
  <div class="result-prob">{p:.0%}</div>
  <div class="bar"><i style="width:{p*100:.1f}%"></i><u style="left:{t*100:.1f}%"></u></div>
  <div class="note">Decision threshold {t:.2f}, selected in Milestone 1</div>
  <div style="display:flex; gap:2rem; margin-top:1.1rem; flex-wrap:wrap;">
    <div><div class="result-label">Predicted class</div>
      <span class="badge {'yes' if yes else 'no'}">{'Podium' if yes else 'Not podium'}</span></div>
    <div><div class="result-label">Actual finish</div><div style="font-weight:600; margin-top:.25rem">{actual_txt}</div></div>
  </div>
</div>""", unsafe_allow_html=True)


def render_explanation_row(res: dict) -> None:
    st.markdown("### Why the model says this")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Local explanation** (SHAP/LIME)")
            if res.get("plot") is not None:
                st.pyplot(res["plot"])
            else:
                df = pd.DataFrame(res["contributions"], columns=["Feature", "Contribution"])
                order = list(df.sort_values("Contribution", key=abs, ascending=False)["Feature"])
                chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("Contribution:Q", title="Push on the podium probability"),
                    y=alt.Y("Feature:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.condition(alt.datum.Contribution > 0, alt.value(GOOD), alt.value(BAD)),
                    tooltip=["Feature", alt.Tooltip("Contribution:Q", format="+.3f")])
                    .properties(height=max(180, 34 * len(df)))
                    .configure_view(strokeWidth=0)
                    .configure_axis(labelColor=TEXT, titleColor=MUTED, gridColor=BORDER, domainColor=BORDER))
                st.altair_chart(chart, **STRETCH)
            st.caption("Green pushes the probability up, red pushes it down.")
    with right:
        with st.container(border=True):
            st.markdown("**In plain language**")
            if res.get("explanation_error"):
                st.markdown('<div class="answer-meta err">API connection error</div>', unsafe_allow_html=True)
            st.markdown(res["explanation"])
            st.markdown(f'<span class="model-id">{esc(res.get("explanation_model", ""))}</span>', unsafe_allow_html=True)
            st.caption("A high contribution means the model relies on that feature, not that it causes a podium.")
            if res.get("graph_context_available") is False:
                st.caption("No earlier graph results were available for this driver and race.")
            if res.get("graph_facts"):
                with st.expander("Knowledge-graph facts used"):
                    for fact in res["graph_facts"]:
                        st.write(fact)


def render_prediction() -> None:
    ss = st.session_state
    if not ss.opt_demo:
        try:
            bounds = podium.read_metadata(podium.artifact_path())["bounds"]
        except (FileNotFoundError, ValueError) as error:
            st.error(f"Could not load the podium model metadata. {error}")
            return
        for group, fields in FEATURES.items():
            FEATURES[group] = [replace(f, low=bounds[f.key][0], high=bounds[f.key][1]) for f in fields]
        ALL_FEATURES[:] = [f for fields in FEATURES.values() for f in fields]
    apply_prefill()
    page_title("Podium prediction", "Enter what is known before the race. The saved Milestone 1 model estimates whether the driver finishes on the podium.")

    if ss.pred_source == "chat":
        st.info("Filled in from your chat message. Values in gray are defaults; edit anything, then press Predict.", icon="💬")

    # Defaulted fields are shown in gray until the user edits them.
    gray = ",".join(f".st-key-feat_{k} input, .st-key-feat_{k} [data-baseweb='select'] div" for k in ss.defaulted)
    if gray:
        st.markdown(f"<style>{gray} {{ color:#667488 !important; font-style:italic; }}</style>", unsafe_allow_html=True)

    form_col, result_col = st.columns([1.5, 1], gap="large")
    with form_col:
        with st.container(border=True):
            st.markdown("**Race**")
            c1, c2 = st.columns(2)
            c1.text_input("Driver", key="pred_driver", placeholder="Optional label", on_change=mark_edited)
            c2.text_input("Grand Prix", key="pred_gp", placeholder="Optional label", on_change=mark_edited)
        for group, fields in FEATURES.items():
            with st.container(border=True):
                st.markdown(f"**{group}**")
                cols = st.columns(2)
                for i, f in enumerate(fields):
                    with cols[i % 2]:
                        render_feature_input(f)
        b1, b2 = st.columns([3, 1])
        predict = b1.button("Predict", type="primary", **STRETCH)
        b2.button("Reset", on_click=reset_prediction, **STRETCH)

        if predict:
            values = {f.key: ss.get(f"feat_{f.key}") for f in ALL_FEATURES}
            errors = validate(values, ss.get("pred_driver", ""))
            ss.pred_errors = errors
            ss.pred_result = None
            if not errors:
                try:
                    with st.spinner("Scoring and explaining…"):
                        ss.pred_result = run_predict(values,
                                                     ss.get("pred_driver", ""), ss.get("pred_gp", ""))
                except (ValueError, FileNotFoundError) as error:
                    ss.pred_errors = [str(error)]

    with result_col:
        if ss.pred_errors:
            with st.container(border=True):
                st.markdown("**No prediction yet. Fix these first:**")
                for e in ss.pred_errors:
                    st.markdown(f"- {e}")
        elif ss.pred_result:
            render_result_card(ss.pred_result)
            if ss.opt_demo:
                st.markdown('<span class="chip demo" style="margin-top:.6rem">demo data</span>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-state"><b>No prediction yet</b>Fill in the features and press Predict.</div>',
                        unsafe_allow_html=True)

    if ss.pred_result and not ss.pred_errors:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        render_explanation_row(ss.pred_result)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
init_state()
render_sidebar()
if st.session_state.view == "Chat":
    render_chat()
else:
    render_prediction()
