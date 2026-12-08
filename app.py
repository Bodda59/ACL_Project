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
NODE_COLORS = {
    "Driver": "#6ea8fe", "Constructor": "#c4a1ff", "Race": "#fbbf24",
    "Circuit": "#34d399", "Season": "#f9a8d4", "Result": "#8f9db0",
}

st.markdown("""
<style>
/* Streamlit sets color-scheme on the app when the reader switches themes. */
.stApp {
    --apex-surface: light-dark(#fffdf8, #241e1a);
    --apex-tint: light-dark(#eae8dd, #352a22);
    --apex-border: light-dark(#d4d2c4, #624a3b);
    --apex-muted: light-dark(#56645a, #c2a68f);
    --apex-accent: light-dark(#265944, #ffa35e);
    --apex-good: light-dark(#26704f, #78cb99);
    --apex-bad: light-dark(#a13b34, #ff9992);
    --apex-warn: light-dark(#9a652b, #edb65d);
}

header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:66rem; padding:3.6rem 2.25rem 5rem; }
section[data-testid="stSidebar"] { border-right:1px solid var(--apex-border); }
.brand { display:flex; align-items:center; gap:.55rem; font:600 2.1rem/1.1 Georgia,serif; letter-spacing:-.06em; }
.brand-sub { margin:.4rem 0 1.9rem; color:var(--apex-muted); font-size:.85rem; }
.apex-mark { display:inline-block; width:1.1rem; height:1.65rem; transform:skew(-18deg);
    background:repeating-linear-gradient(90deg,var(--apex-accent) 0 4px, transparent 4px 6px); }
.page-title h1 { font:normal clamp(2.3rem,5vw,3.8rem)/1.04 Georgia,serif;
    letter-spacing:-.048em; color:inherit; padding:0; margin:0; text-wrap:balance; }
.page-sub { max-width:57ch; color:var(--apex-muted); margin:.7rem 0 1rem; }
.st-key-chat_welcome { max-width:48rem; margin:clamp(1.5rem,13vh,9rem) auto 0; }
.st-key-chat_welcome h1 { font-size:clamp(2.5rem,5vw,4.4rem); margin-bottom:1.1rem; }
.st-key-chat_welcome .stButton button { justify-content:flex-start; text-align:left; padding:.75rem 1rem; }
.stButton button { border-radius:12px; }
section[data-testid="stSidebar"] [role="radiogroup"] label { width:100%; padding:.35rem .65rem; border-radius:8px; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:light-dark(#dfe8dc, #493222); font-weight:600; }
[data-testid="stChatInput"] { border:1px solid var(--apex-border); border-radius:16px; background:var(--apex-surface);
    box-shadow:0 3px 12px #24362d0c; }
[data-testid="stChatInput"]:focus-within { outline:2px solid var(--apex-accent); outline-offset:2px; }
[data-testid="stChatMessage"] { background:transparent; padding:.8rem .25rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background:light-dark(#efeee5, #30261f); border-radius:16px; padding:1rem; }
.cache-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(105px,1fr)); gap:.65rem; }
.cache-cell { border-left:2px solid var(--apex-border); padding-left:.6rem; overflow-wrap:anywhere; }
.cache-cell.changed { border-color:var(--apex-accent); } .cache-cell.reused { border-color:var(--apex-good); }
.k,.t,.note,.answer-meta,.result-label { color:var(--apex-muted); font-size:.8rem; }
.cache-cell .v { font-weight:600; } .cache-cell .empty { font-weight:400; }
.chip,.model-id,.badge { display:inline-block; border-radius:6px; padding:.2rem .55rem; font-size:.78rem; }
.chip { color:var(--apex-muted); background:var(--apex-tint); margin:0 .3rem .25rem 0; }
.chip.accent,.model-id,.badge.yes { color:var(--apex-accent); background:light-dark(#e2ece1, #452f20); }
.model-id { font-family:ui-monospace,monospace; overflow-wrap:anywhere; }
.clarify,.refusal { border-left:3px solid var(--apex-warn); padding:.4rem .9rem; }
.refusal { border-color:var(--apex-muted); }
.result-card { background:var(--apex-surface); border:1px solid var(--apex-border); border-top:4px solid var(--apex-accent);
    border-radius:14px; padding:1.15rem 1.4rem; }
.result-prob { font:normal 3.8rem/1.15 Georgia,serif; color:var(--apex-accent); }
.badge.no { color:var(--apex-bad); background:light-dark(#f7e5df, #422622); }
.bar { height:7px; background:var(--apex-tint); border-radius:1rem; margin:.7rem 0 .4rem; position:relative; }
.bar i { display:block; height:100%; border-radius:1rem; background:var(--apex-accent); }
.bar u { position:absolute; top:-3px; width:2px; height:13px; background:currentColor; }
[data-testid="stGraphVizChart"] .edge text { fill:var(--apex-muted); }
[data-testid="stGraphVizChart"] .edge path { stroke:var(--apex-muted); }
[data-testid="stGraphVizChart"] .edge polygon { fill:var(--apex-muted); stroke:var(--apex-muted); }
@media(max-width:700px) { .block-container { padding:3.6rem 1rem 4rem; }
    .st-key-chat_welcome { margin-top:1rem; } }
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
    "season_overview": "Season overview",
    "recorded_issues": "Recorded issues",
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
    "Predict Norris at the 2024 Miami Grand Prix from P3.",
]


@dataclass(frozen=True)
class Feature:
    key: str
    label: str
    low: float
    high: float
    help: str
    unit: str = ""
    kind: str = "int"     # int/float number box or binary flag


# Valid ranges: adjust/justify them from your Milestone 1 data.
FEATURES: dict[str, list[Feature]] = {
    "Starting grid": [
        Feature("grid", "Adjusted grid slot", 1, 40, "Position used by the Milestone 1 model. A recorded 0 is shifted behind the numbered slots.", "position"),
        Feature("no_grid_slot", "No numbered grid slot", 0, 1, "Yes when the entry had no numbered grid position.", kind="flag"),
    ],
    "Championship standings": [
        Feature("driver_standing_before", "Driver standing before race", 1, 100, "Championship rank before this race.", "rank"),
        Feature("constructor_standing_before", "Constructor standing before race", 1, 100, "Team championship rank before this race.", "rank"),
        Feature("driver_unranked", "Driver unranked", 0, 1, "Yes when the driver had no recorded standing yet.", kind="flag"),
        Feature("constructor_unranked", "Constructor unranked", 0, 1, "Yes when the constructor had no recorded standing yet.", kind="flag"),
        Feature("driver_gp_points_before", "Driver points before race", 0, 500, "Points earned in earlier Grands Prix this season, excluding sprints.", "points", "float"),
    ],
    "Recent form": [
        Feature("driver_podium_last5", "Driver podium rate, last 5 races", 0, 1, "Share of earlier appearances ending on the podium. Enter 0.4 for two in five.", "fraction", "float"),
        Feature("constructor_podium_last5", "Constructor podium rate, last 5 races", 0, 1, "Average of the team’s podium shares across its previous five recorded races.", "fraction", "float"),
    ],
    "Experience and age": [
        Feature("driver_age", "Driver age", 15, 100, "Age in years on race day.", "years", "float"),
        Feature("driver_prior_appearances", "Prior driver appearances", 0, 1000, "Recorded race appearances before this race.", "races"),
        Feature("constructor_prior_recorded_races", "Prior constructor races", 0, 10000, "Recorded constructor races before this race.", "races"),
    ],
    "Race context": [
        Feature("is_home", "Home race", 0, 1, "Yes when the race is in the driver's home country.", kind="flag"),
        Feature("year", "Season year", 1950, 2024, "The Milestone 1 dataset covers seasons 1950 to 2024.", "year"),
    ],
}
ALL_FEATURES = [f for fs in FEATURES.values() for f in fs]
FEATURE_BY_KEY = {f.key: f for f in ALL_FEATURES}

# Widget-state keys that must survive switching between the two views.
PERSISTENT_PREFIXES = ("feat_", "pred_", "model_", "view")


# ---------------------------------------------------------------------------
# Live services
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


def pipeline_handle(message, model_ids):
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
        return {"type": kind, "text": turn.reply,
                "options": (turn.clarification or {}).get("options", [])}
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
# Session state
# ---------------------------------------------------------------------------
def init_state() -> None:
    ss = st.session_state
    # A browser already open during the upgrade may still hold preview results.
    if ss.pop("opt_demo", False):
        new_chat()
        reset_prediction()
        ss.pop("pending_view", None)
        ss.pop("prefill", None)
    for key, val in {
        "messages": [], "cache": {}, "last_intent": "", "last_changed": [], "last_reused": [],
        "pred_result": None, "pred_errors": [], "pred_source": "manual", "defaulted": set(),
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
def new_chat() -> None:
    ss = st.session_state
    ss.pop("chat_session", None)
    ss.messages, ss.cache = [], {}
    ss.last_intent, ss.last_changed, ss.last_reused = "", [], []
    ss.view = "Chat"


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="brand"><span aria-hidden="true" class="apex-mark"></span>Apex</div>'
                    '<div class="brand-sub">Formula 1 assistant</div>', unsafe_allow_html=True)
        st.button("New chat", icon=":material/add:", on_click=new_chat, **STRETCH)
        st.radio("Workspace", ["Chat", "Podium prediction"], key="view")
        st.divider()
        with st.expander("Language models"):
            st.selectbox("Primary model", MODEL_OPTIONS, key="model_a",
                         help="Writes the first chat answer and the podium explanation.")
            st.selectbox("Comparison model", MODEL_OPTIONS, key="model_b")
            if st.session_state.model_a == st.session_state.model_b:
                st.caption("Choose a different comparison model to see two answers.")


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
    st.markdown(f'<div class="cache-grid">{"".join(cells)}</div>'
                '<div class="note" style="margin:.5rem 0 1.2rem">A follow-up such as “And in 2020?” keeps these values and replaces only the one it names.</div>',
                unsafe_allow_html=True)


def graph_to_dot(graph: dict) -> str:
    lines = ['digraph G {', 'rankdir=LR; bgcolor="transparent";',
             f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fontcolor="#0b1220", color="transparent"];',
             'edge [color="#82776c", fontcolor="#82776c", fontname="Helvetica", fontsize=9];']
    for n in graph["nodes"]:
        color = NODE_COLORS.get(n["label"], "#b6b4ac")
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
            st.markdown(a["text"])
            if a.get("error"):
                st.caption("API connection error · Showing the retrieved graph facts.")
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
        st.markdown(chips, unsafe_allow_html=True)
        if m.get("rows"):
            render_answer_columns(m)
        else:
            st.markdown('<div class="clarify">The knowledge graph has no data for that question.</div>', unsafe_allow_html=True)
        render_trace(m)
    elif kind == "clarify":
        st.markdown(f'<div class="clarify">{esc(m["text"])}</div>', unsafe_allow_html=True)
        if idx == len(st.session_state.messages) - 1:
            for number, option in enumerate(m.get("options", [])):
                if st.button(option["label"], key=f"choice_{idx}_{number}"):
                    st.session_state.choice_reply = option["reply"]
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
    if ss.messages:
        page_title("Race conversation", "")
        with st.expander("Conversation context"):
            render_cache_strip()
        for i, m in enumerate(ss.messages):
            with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/flag:"):
                if m["role"] == "user":
                    st.markdown(m["text"])
                else:
                    render_assistant(i, m)
        prompt = st.chat_input("Ask a follow-up or a new F1 question", key="conversation_prompt")
    else:
        with st.container(key="chat_welcome"):
            page_title("What would you like to know about F1?", "")
            prompt = st.chat_input("Ask about a race, driver or podium chance", key="opening_prompt")
            cols = st.columns(2)
            for i, question in enumerate(EXAMPLE_QUESTIONS):
                if cols[i % 2].button(question, key=f"ex_{i}", **STRETCH):
                    prompt = question

    prompt = ss.pop("choice_reply", None) or prompt
    if prompt:
        ss.messages.append({"role": "user", "text": prompt})
        try:
            with st.spinner("Searching the knowledge graph…"):
                resp = pipeline_handle(prompt, list(dict.fromkeys([ss.model_a, ss.model_b])))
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
    model = saved_model(podium.artifact_path())
    medians = dict(zip(model.features, model.medians, strict=True))
    if "year" in supplied:
        record = model.find_record(ss.pred_driver, ss.pred_gp, supplied["year"])
    for f in ALL_FEATURES:
        default = record[f.key] if record is not None and pd.notna(record[f.key]) else medians[f.key]
        value = supplied.get(f.key, default)
        ss[f"feat_{f.key}"] = (float if f.kind == "float" else int)(value)
    ss.defaulted = {f.key for f in ALL_FEATURES if f.key not in supplied}
    ss.pred_source = "record" if record is not None else "median"
    ss.pred_result, ss.pred_errors = None, []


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
            st.markdown("**Feature contributions (SHAP)**")
            if res.get("plot") is not None:
                st.pyplot(res["plot"])
            else:
                df = pd.DataFrame(res["contributions"], columns=["Feature", "Contribution"])
                df["Feature"] = df["Feature"].map(lambda key: FEATURE_BY_KEY[key].label)
                order = list(df.sort_values("Contribution", key=abs, ascending=False)["Feature"])
                chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("Contribution:Q", title="Change in podium probability", axis=alt.Axis(format="+.0%")),
                    y=alt.Y("Feature:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.condition(alt.datum.Contribution > 0, alt.value("#42865c"), alt.value("#c26159")),
                    tooltip=["Feature", alt.Tooltip("Contribution:Q", format="+.3f")])
                    .properties(height=max(180, 34 * len(df)))
                    .configure_view(strokeWidth=0))
                st.altair_chart(chart, **STRETCH)
            st.caption("Green pushes the probability up, red pushes it down.")
    with right:
        with st.container(border=True):
            st.markdown("**In plain language**")
            if res.get("explanation_error"):
                st.caption("API connection error · Showing a summary of the computed contributions.")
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

    if ss.pred_source in ("record", "median"):
        source = ("the saved pre-race record, with training medians for missing values"
                  if ss.pred_source == "record" else "training-data medians")
        st.info(f"Gray fields are editable defaults from {source}. Review them before predicting.")

    # Defaulted fields are shown in gray until the user edits them.
    gray = ",".join(f".st-key-feat_{k} input, .st-key-feat_{k} [data-baseweb='select'] div" for k in ss.defaulted)
    if gray:
        st.markdown(f"<style>{gray} {{ color:light-dark(#666960, #b8aaa0) !important; font-style:italic; }}</style>", unsafe_allow_html=True)

    result_area = st.container()
    with st.container():
        with st.container(border=True):
            st.markdown("**Race**")
            c1, c2 = st.columns(2)
            c1.text_input("Driver", key="pred_driver", placeholder="Optional label", on_change=mark_edited)
            c2.text_input("Grand Prix", key="pred_gp", placeholder="Optional label", on_change=mark_edited)
        for group, fields in FEATURES.items():
            with st.expander(group, expanded=True):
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
                        ss.pred_result = pipeline_predict(values, ss.pred_driver, ss.pred_gp, ss.model_a)
                except (ValueError, FileNotFoundError) as error:
                    ss.pred_errors = [str(error)]

    with result_area:
        if ss.pred_errors:
            with st.container(border=True):
                st.markdown("**Check these inputs**")
                for e in ss.pred_errors:
                    st.markdown(f"- {e}")
        elif ss.pred_result:
            render_result_card(ss.pred_result)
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
