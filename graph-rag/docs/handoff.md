# Team handoff: Parts 1–3 and remaining work

Updated 1 December 2026. Assignment deadline: 10 December 2026, 23:59.
This is the single active reference for status, implementation, integration and
remaining work. [README](../README.md) is the setup/run entry point. The assignment
PDF is authoritative; the external Sections 1–3 checklist is a review aid.

**Parts 1–3 are implemented and reviewed enough for prediction/UI integration to
continue. They are not a claim that the whole project or its final evaluation is
finished.** MS1, MS2 and graph schema/data were not changed by these reviews.

## Contents

- [Current status](#current-status)
- [Part 1: understanding and session memory](#part-1-understanding-and-session-memory)
- [Part 2: graph retrieval](#part-2-graph-retrieval)
- [Part 3: grounded answers](#part-3-grounded-answers)
- [Integration API](#integration-api)
- [Files and commands](#files-and-commands)
- [Evidence and archives](#evidence-and-archives)
- [Review changes, 9 December 2026](#review-changes-9-december-2026)
- [Remaining work: Parts 4–6](#remaining-work-parts-46)

## Current status

| Area | Ready now | Still outstanding |
|---|---|---|
| Part 1 | Ten shared labels, rule and embedding classifiers, entities, clarification, session behavior | Final question/label review and UI cache demonstration |
| Part 2 | 49 chat templates, three pre-race templates, parameters/filters, no-data handling, trace payload | UI rendering and final integrated QA |
| Part 3 | Grounded prompts, zero-/few-shot, three selected models, fallback, logs, comparison runner | Rated post-fix live comparison, manual ratings and report |
| Part 4 | Prediction routing/prefill and earlier graph-fact queries | Saved-model execution, feature form/computation, live SHAP/LIME and explanation |
| Part 5 | PipelineResult/to_dict backend boundary | Streamlit chat/prediction views and integration |
| Part 6 | Baselines, raw outputs, draft questions and reusable evaluation tools | Final evaluation, measured improvement and submission/report assembly |

**Verification:** 540 tests passed: 157 in tests/part1, 320 in tests/part2 and 63 in
tests/part3. Neo4j checks are read-only; provider tests simulate HTTP and do not
spend model quota. Backend QA passed 48 cases / 52 turns, including 45 query-fact
turns. These checks do not prove perfect classification, every possible query's
correctness, LLM faithfulness, UI behavior or prediction-model execution.

## Part 1: understanding and session memory

Implementation is under src/acl_ms3/understanding/ and the understanding/session
paths in pipeline.py. Both classifiers share understanding/intents.py::LABELS.

| Public label | Supported family |
|---|---|
| driver_performance | Driver profiles/history, results, totals and rankings |
| constructor_performance | Team profiles/rosters, performance, reliability and rankings |
| head_to_head | Supported driver/team comparisons |
| race_circuit_facts | Race results/details and circuit facts/history |
| qualifying_grid | Qualifying records, grids, poles, Q3 and grid-to-finish gains |
| pit_stops | Recorded stop counts, laps and durations |
| season_overview | Calendars, participants, GP points leaders and team changes |
| recorded_issues | Recorded issue labels/counts, affected races and yearly comparisons |
| podium_prediction | Route to prediction with available prefill; no prediction execution here |
| out_of_scope | Unsupported topics and standalone database metadata |

Rules remain deployed by default: they have readable decision reasons and perform
better on retained development evidence. The neural alternative uses local
BAAI/bge-small-en-v1.5 through FastEmbed. It embeds examples once per classifier
instance and uses cosine similarity; reuse the pipeline rather than rebuilding it
per message. Minimum score is 0.77 and margin is 0.015. Low/close scores clarify;
similarity alone never establishes out-of-scope. Threshold provenance is in
data/embedding_settings.json. Name masking focuses similarity on question shape.
This is a practical local baseline, not a claim that it is the best embedding model.

The gazetteer resolves full names/surnames, aliases, codes and circuit names/cities.
It finds candidates; the pipeline narrows them and asks when ambiguity remains.
Missing required information also asks. Genuine short follow-ups retain intent
and replace named details; new full questions reset optional filters. Off-topic
detours preserve cache/pending clarification. Sessions and surname choices are
per user. Spell correction remains deferred.

| Preserved measurement | Rules | Embeddings | Meaning |
|---|---:|---:|---|
| Original 70-question, earlier 14-label baseline | 66/70 | 56/70 | Historical; not directly comparable to current taxonomy |
| Current ten-family, 74-question regression | 74/74 | 69/74 | Seen questions; one neural wrong label and four clarifications |
| Current conversation sequences | 10/10 | 8/10 | Seen dialogue regressions |

The 74-question draft has four or more labelled question types per family, but
labels alone do not establish distinct questions. Four issue questions overlap
masked development examples. Several prediction probability/forecast questions
are paraphrases. Review final wording and distinct input/clarification scenarios
with the prediction owner after integration; do not present this as an unseen set.

## Part 2: graph retrieval

retrieval/router.py selects fixed templates in retrieval/templates.py. The LLM
never writes Cypher. User values are separate parameters; unsupported filters are
rejected/clarified rather than silently dropped. Templates preserve MS2 directions,
return named columns and end in LIMIT. Empty rows return a fixed no-data message
and skip LLM generation. neo4j_client.py uses read routing; subgraph.py formats traces.

Representative mappings (full required/optional lists are declared by each Template):

| Family | Representative queries | Inputs / multi-hop evidence |
|---|---|---|
| Driver performance | T_driver_stats, T_driver_profile, T_driver_points_by_season, T_rank_drivers | Driver; optional period/team/circuit. Driver ← Result → Race → Season/Circuit |
| Constructor performance | T_constructor_stats, T_constructor_profile, T_constructor_points_split, T_constructor_drivers | Team; optional period/circuit. Constructor ← Result → Race → Season |
| Head-to-head | T_h2h_teammates, T_h2h_drivers_totals, T_h2h_drivers_grid, T_h2h_constructors | Two drivers/teams. Driver ← Result → Race ← Result → Driver |
| Race/circuit facts | T_race_classification, T_race_driver_result, T_race_details, T_circuit_profile | Race; driver+race for individual result; circuit for profile. Race ← Result → Driver |
| Qualifying/grid | T_race_qualifying, T_driver_qualifying_race, T_driver_poles, T_driver_q3, T_race_grid_gains | Race or driver+race; optional period. Driver ← Qualifying → Race |
| Pit stops | T_race_pitstop_extremes, T_race_pitstop_average, T_driver_pitstops_race, T_driver_pitstops_season | Race, driver+race or driver+season. PitStop → Driver; PitStop → Race |
| Season/history | T_season_calendar, T_season_driver_points, T_season_participants, T_team_changes | Season, or two seasons. Season ← Race ← Result → Driver/Constructor |
| Recorded issues | T_issue_event, T_issue_summary, T_issue_events, T_issue_comparison | Event/participant/venue/period. Result → Status; Result → Race → Circuit |

These establish at least three multi-hop and two multi-entity question types.
Compared with ../ACL-MS2/queries.txt, six concrete new query tasks are race
classification, circuit location/coordinates, individual qualifying position/times,
pit-lane duration, driver birth date/profile, and constructor nationality/profile.
These are query capabilities inside broad families, not six extra classifier labels.
No separate TA approval of exact family boundaries is claimed.

Every template has real/empty execution cases. Selected calculations and traces
are independently checked against the unchanged MS2 CSVs, including shared entries,
points, team/driver rankings, year/round filters, pit averages and table/graph
selection. Question-type checks supply the expected intent to isolate retrieval;
they are not classifier-accuracy measurements.

Important definitions:

- Points are Grand Prix points, not official championship standings. Existing start
  counting follows MS2's exclusion of Did not qualify, Did not prequalify and Withdrew;
  this is a data convention, not a universal rule for actual race starts.
- Constructor podiums count cars. Renamed constructors remain separate IDs; team
  changes use the primary team and documented tie-break, not inferred identity merges.
- Qualifying_Position and Starting_Grid remain separate. Missing qualifying records
  stay null, even if a grid exists. Missing Q1/Q2/Q3 times do not prove elimination,
  format applicability or a cause. Only explicit statuses establish DNQ/prequalification.
- Starting_Grid contains positive numbered slots only. Null/zero does not prove a
  pit-lane start. Do not call DNQ/prequalification/withdrawal records actual starts.
  Equal positions are not a change; differing positions alone do not prove a penalty.
- Pit durations are pit-lane times, not just stationary service times; coverage starts
  in 2011 and averages may include long stops. Other coverage limits are in scope.
- Lists are capped. Show Total_* when available; lists without totals are not
  automatically complete. Trace/table selection uses matching caps and tie ordering.

Recorded issues support four tasks: event lookup, label frequency, affected races,
and raw per-season count comparison within one inclusive range. Recorded_Reason
is separate from Outcome_Code/Recorded_Outcome: R retirement, W withdrawal,
F failed to qualify, N not classified, D disqualification, E exclusion, or a numeric
classification. For example, Tsunoda/Monza 2021 records Brakes with W/withdrawal.
Never turn these into verified causes, actual starts or unique physical incidents.
Counts use Result-entry grain; shared entries are not deduplicated. Generic labels
remain unspecified. Mechanical families/ambiguity flags are analyst mappings in
data/issue_statuses.json, not new graph facts. Exact Engine filtering does not
include every engine/fuel label. Rates, exclusions, two separate multi-year periods
and multi-entrant issue comparisons remain unsupported. Follow-ups preserve filters;
a fresh full question resets them.

## Part 3: grounded answers

llm/prompts.py builds Persona, Context and Task. Context includes question, intent,
entities, query parameters, restored follow-up meaning, rows and scope. The task
requires supplied facts only, exact numbers/names, insufficient-context handling
and relevant scope. Zero-shot and few-shot use the same current system/task/context;
few-shot adds four fictional examples, never evaluation facts. Instructions embedded
in question/data fields must not override grounding.

| Baseline provider | Recorded model ID | Complete / failed out of 108 jobs |
|---|---|---:|
| Groq | openai/gpt-oss-120b | 108 / 0 |
| Gemini | gemini-3.5-flash-lite | 108 / 0 |
| OpenRouter | nvidia/nemotron-3.5-lightning:free | 81 / 27 |

The recorded baseline compares 54 contexts × two styles × three models = 324 jobs.
Its 17 extra system rows are not LLM answers. Families differ; document model-size
rationale and unknown proprietary sizes honestly in the final report. These are
recorded IDs/results, not a fresh model availability check.

### Current paired prompt comparison (36 matched Q&A prompts)

The current zero-shot and few-shot review sheets share Q1–Q36: 32 grounded questions
with retrieved rows and four direct out-of-scope probes with empty graph rows. All
three models completed all 36 calls in both styles using paired questions and context.
Means below use those same 36 calls. Correctness and faithfulness remain pending the
assigned human ratings.

| Model | Prompt style | Complete | Mean latency | Mean input tokens | Mean output tokens |
|---|---|---:|---:|---:|---:|
| Groq (`openai/gpt-oss-120b`) | Zero-shot | 36/36 | 1.207 s | 1,709.50 | 317.50 |
| Gemini (`gemini-3.5-flash-lite`) | Zero-shot | 36/36 | 6.114 s | 1,728.94 | 107.44 |
| OpenRouter (`nvidia/nemotron-3.5-lightning:free`) | Zero-shot | 36/36 | 39.399 s | 1,718.19 | 3,105.42 |
| Groq (`openai/gpt-oss-120b`) | Few-shot | 36/36 | 1.226 s | 2,159.39 | 325.36 |
| Gemini (`gemini-3.5-flash-lite`) | Few-shot | 36/36 | 2.274 s | 2,186.06 | 122.11 |
| OpenRouter (`nvidia/nemotron-3.5-lightning:free`) | Few-shot | 36/36 | 25.013 s | 2,205.08 | 2,541.50 |

Q33–Q36 are out-of-scope model probes with empty graph rows; score their refusal
behavior and faithfulness manually. The app’s own fixed-refusal behavior is assessed
separately. Q37–Q40 are prediction explanations under a separate fixed prompt; assess
explanation fidelity separately, not as a zero-/few-shot comparison. A fifth prediction
case (Q41) is supplementary in the zero-shot run and is outside the 40-question sheets.

**Fallback is required by the assignment:** a failed/missing-key/incomplete model
response shows only API connection error plus a direct reading of retrieved rows.
For example, the code can display Driver: Norris; Points: 116. This is not another
model or provider generating an answer. Non-final/empty/malformed responses are
rejected, complete reasoning wrappers are stripped and unfinished reasoning is
rejected. Available token usage is retained in logs on fallback; missing usage or
latency stays null. Exclude fallback output from model-quality/successful-call means.
The existing ISO-date guard is narrow; it cannot prove general faithfulness.

Authorized numbered team keys are a separate mechanism: missing/401 keys may fall
through, while HTTP 429 has bounded retries/Retry-After and per-key/model cooldowns.
A working key is preferred. All keys limited pauses that model in evaluation;
payment/access/model/service/content failures do not trigger key substitution.
The model/prompt stay fixed. Incomplete responses do not trigger another-key retry.
Successful-call latency excludes earlier credential attempts and backoff.
Model IDs split at the first colon; Groq uses max_completion_tokens and other
supported adapters use max_tokens for optional completion caps. Current prefixes
are groq/gemini/openrouter; older Ollama/Mistral mappings remain supported/tested.
No model/provider substitution occurs. Secrets stay in ignored .env/environment.
The .env file is untracked and absent from accessible .env commit history; this
review was not a full historical secret scan.

Recent fixes/checks:

- Leclerc/Monza 2019 already filtered circuit 14 and returned one win. Future rating
  sheets now include entity/filter evidence that older exports omitted.
- Prediction routing already produced prefill. Future sheets capture/export that
  payload; old contexts without captured payloads are not reconstructed as observations.
- Prompt rules were tightened against invented exclusions, database-wide coverage
  claims, irrelevant scope boilerplate, raw field names, unsupported causes and
  explanations of qualifying/grid changes when no difference exists.
- One new regression exposed available usage being dropped from incomplete-response
  fallback logs. It failed before the fix and passes now. Public error/fallback stayed
  the same. The frozen baseline remains unchanged; no measured LLM-quality gain is claimed.

## Integration API

Create the pipeline once as a shared resource; keep Session separate for each user.

```python
from acl_ms3.pipeline import Pipeline
from acl_ms3.understanding.session import Session

pipeline = Pipeline()  # e.g. st.cache_resource
session = Session()    # e.g. st.session_state; never share between users
result = pipeline.handle(
    "Who won the 2019 German Grand Prix?", session,
    models=pipeline.available_models()[:2], prompt_style="zero_shot",
)
payload = result.to_dict()
```

handle updates session in place. available_models supplies UI dropdown IDs; the UI
chooses two. Invalid prompt styles fail before retrieval. Settings come from .env
or environment variables. PipelineResult/to_dict is the existing backend boundary;
no additional UI adapter is needed.

| result.status | UI action | Retrieval trace |
|---|---|---|
| answer | Show each entry in answers, labelled by model | Yes |
| no_data | Show reply; no model call | Yes, empty rows |
| clarify | Show clarification/question/options in the same chat | No |
| out_of_scope | Show reply | No |
| prediction | Open prediction view and prefill prediction | No |
| unsupported | Show reply explaining unsupported operation/filter | No |
| error | Show reply that the graph could not be queried | No |

Result fields:

| Fields | Meaning |
|---|---|
| message, prompt_style, request_context | Original latest message, chosen style, restored request meaning |
| status, reply, intent, intent_info | Control flow; fixed reply; one of ten labels; classifier method/status/reason and top-three neural scores |
| entities | Current turn's slots as {slot: {value, label, source}}; source is message/cache/choice/derived |
| cache | {intent, slots: {slot: {value, label}}, surname_choices, query_options}; display it |
| clarification | {question, slot, options: [{label, reply, value}]} or null |
| template_id, cypher, params | Exact selected/executed template and separate parameter values |
| rows, scope_note | Named result columns (possibly empty) and coverage/definition notes |
| graph | Nodes/edges/statements for graph-shaped results, otherwise null |
| answers | One answer object per requested model; format below |
| prediction | {driver_id, race_id, grid}; any value may be null |
| log | Recorded turn; written by default to eval/results/turns.jsonl |

When a clarification option is clicked, call handle(option['reply'], session).
Options are empty for typed details such as a season. A wrong entity type repeats
the question without modifying the unfinished request. New supported full questions
cancel pending clarification; out-of-scope detours preserve it. After an unsupported,
unrecognized or graph-failed request, short fragments ask for the full question;
valid no-data queries keep context. query_options preserves applicable limit,
slowest, kind, issue_statuses and issue_outcome for same-query follow-ups; explicit
changes replace them, fresh full questions reset them.

Invalid/blank inputs, top-N outside 1–25, nonpositive rounds, negative grids,
excessive entrants/venues and unsupported exclusion/full-date filters clarify
without querying. Pending clarification survives invalid replies. Out-of-coverage
years and empty open-ended ranges are retained, not changed into a different query.
A standalone unknown name does not reuse an old driver/team; pronouns and genuine
short follow-ups can. A new full question beginning And/Also still starts fresh.

```json
{"model":"groq:<model>","text":"...","error":null,"used_fallback":false,
 "latency_s":0.84,"input_tokens":512,"output_tokens":61,"prompt":"..."}
```

For fallback, error is exactly API connection error and used_fallback is true;
show only that error plus text, not private provider details. Token usage may be
present for rejected responses; exclude all fallback answers from quality means.
Each selected model is handled independently, so one failure does not hide another.

```json
{"nodes":[{"id":"n1","label":"Driver","caption":"Example Driver",
           "properties":{"driverId":1}}],
 "edges":[{"source":"n2","target":"n1","type":"BY_DRIVER"}],
 "statements":["(Result)-[:BY_DRIVER]->(Driver)"]}
```

The graph JSON above illustrates field shapes, not a complete subgraph. IDs are
local to a result. Draw graph-shaped results and show node/edge tables and statements;
for aggregates, graph is null and rows are sufficient. Qualifying traces can include
existing Result nodes for grid-only evidence; this does not establish qualifying
availability. Returned qualifying columns are Qualifying_Position, Starting_Grid,
Q1/Q2/Q3, Source and Recorded_Result_Status (a list); they are not schema changes.

### Prediction handoff and pre-race facts

Only available prefill is returned. Missing fields are left null for the form;
no prediction feature is computed here. An ambiguous surname can yield null
driver_id. The UI/prediction owner resolves inputs, shows defaults in gray and
runs the saved model only when the user requests prediction.

The three support templates below use Race.date < date($before_date). Pass the
scored race's own YYYY-MM-DD date, not the current date. They are not chat intents.

| Template | Required inputs | Optional | Main output |
|---|---|---|---|
| T_pre_driver_circuit_record | driver_id, circuit_id, before_date | — | Driver/circuit, starts/wins/podiums, average finish, season range |
| T_pre_constructor_reliability | constructor_id, before_date | since_date | Entries/classified/rate and first/last earlier race date |
| T_pre_driver_recent_results | driver_id, before_date | limit (default 5) | Earlier date/race/team/grid/finish/points/status rows |

Without since_date, reliability covers all earlier team history. Use Template.params
and pipeline.graph.run(template.cypher, params); [] means no earlier graph facts.
The prediction owner can reuse llm.providers.chat and must handle ApiError.

## Files and commands

| Location | Purpose / reason to keep |
|---|---|
| src/acl_ms3/understanding/ | Rules, embeddings, extraction, gazetteer and session state |
| src/acl_ms3/retrieval/ | Query routing/templates, Neo4j reads and graph formatting |
| src/acl_ms3/llm/, pipeline.py, turnlog.py | Grounded prompts, adapters/fallback, orchestration and logs |
| tests/part1/, part2/, part3/ | Reusable bug regressions; the app does not import tests |
| scripts/demo.py | CLI integration demo; can use live providers |
| scripts/check_models.py | Live provider access probe; consumes quota, not a quality evaluation |
| scripts/import_local_graph.py | Optional local setup using unchanged MS2 importer; do not rerun merely to review |
| scripts/evaluate_part1.py | Two-classifier accuracy/confusion matrices and dialogue regression |
| scripts/review_classifiers.py | Development error/calibration tool; also supplies the confusion writer used above |
| scripts/stress_part1.py | Correlated wording sweep; its cases are used by regression tests |
| scripts/evaluate_qa.py | Live read-only gold/result/filter checks; helpers are reused by LLM evaluation |
| scripts/evaluate_llm.py | Freeze contexts, compare/resume models/styles, export and print rating items |
| data/gazetteer.json | Cached graph names/IDs; aliases.json adds explicit wording aliases |
| data/intent_examples.json, embedding_settings.json | Neural examples and runtime score/margin configuration |
| data/issue_statuses.json | Conservative label groups/families/ambiguity mappings |
| data/classifier_development.json | Development calibration/review cases; also detects seen wording in evaluation |
| eval/part1_questions.json, part1_conversations.json | Draft intent questions and multi-turn expectations |
| eval/qa_questions.json | Draft backend QA: expected template/slots, with gold facts queried live |
| eval/llm_questions.json | Draft generation/boundary cases and literal-review hints |

These eight scripts, six data files and four evaluation input files have distinct
consumers/purposes. Merging them would mix development, runtime and evaluation
responsibilities. None is an unused file identified for deletion in this review.
The 1 December script/data audit compared the gazetteer with the live local graph:
861 drivers, 212 constructors, 77 circuits and 1,125 races match. All alias targets,
139 status labels and the 94-case calibration path/hash/settings agree. No data
rewrite or classifier retuning was needed. All eight scripts have a safe --help
path. LLM --print-items now reads existing sheets without regenerating any files;
if no sheet exists, it reports that instead of creating replacement evidence.
Do not recreate the final question set blindly: keep known questions as regressions
and review final wording/labels/coverage after integration.

Run all checks with .venv/bin/python -B -m pytest -q; add tests/part1, part2 or part3
for a focused run. Database tests need running Neo4j; no test calls a live LLM.
Evaluation scripts need a new --output directory. evaluate_part1 uses --regression
for seen questions. LLM --prepare reads the graph without generation; --run uses
frozen prompts/models/rows and provider quota; --print-items only reads the saved rating items.
Never run exports into a protected baseline. Existing rater edits are preserved.

## Evidence and archives

Paths below are under eval/results/ unless explicitly beginning docs/.

| Evidence | Location |
|---|---|
| Raw zero-shot/few-shot source runs (matched supported rows; few-shot direct OOS probes excluded from canonical results) | qualitative_2026_12_08/ and qualitative_few_shot_2026_12_09/ |
| Superseded 54-question LLM run | archive/llm_ten_families_2026_11_30/; historical only |
| Historical 14-intent LLM runs | old_14_intents/llm_baseline_2026_11_29/ and old_14_intents/llm_partial_context_fix_2026_11_29/; archived, not current-ten-family quality results |
| Classifier evidence | old_14_intents/part1_baseline_2026_11_29/ (historical 14 labels); part1_ten_families_final_2026_11_30/, classifiers_ten_families_2026_11_30/, classifier_2026_12_08/ (ten labels) |
| Current backend QA | part2_review_2026_12_01/ |
| Pre-fix prompt/evidence index and first-fix verification | checkpoint_2026_12_01_96e6d9c/, part3_review_fixes_2026_12_01/ |
| Seventeen intermediate/superseded runs, 145 files | archive/superseded_development_runs_2026_12_01.zip |
| Original Part 1/2/3 notes/tests and consolidation sources | docs/archive/part1_notes_before_review_2026_12_01.zip, part2_notes_before_review_2026_12_01.zip, part3_notes_before_review_2026_12_01.zip, handoff_sources_2026_12_01.zip |
| Retrieval review before / after the out-of-scope fix (26 probes, 12 controls, 8 assignment examples, 52-query audit) | retrieval_review_2026_12_09_before/, retrieval_review_2026_12_09_after/ |
| Backend QA before / after the fix, and classifier regression after it | qa_2026_12_09_before_fix/, qa_2026_12_09_after_fix/, classifier_2026_12_09_after_fix/ |

The historical 14-intent runs are grouped under old_14_intents/ without changing their
contents. The frozen 2026-12-01 checkpoint manifest keeps the original pre-move paths;
old_14_intents/README.md maps those paths to the archived directories. Do not use those
results as current ten-intent metrics. Other protected evidence and raw logs remain intact.

Every turn log includes message, intent/entities, template/Cypher/params, rows,
prompt/answer/model, latency/tokens, prompt style, session and fallback status.
Keep API failures separate from successful-response means; system refusals are
app/gate behavior, not intrinsic LLM refusal. Literal matching flags are review
hints, not semantic correctness/faithfulness scores. The zero-shot review is docs/Milestone_3_Review_Sheet.html and its PDF; the few-shot
review is docs/Milestone_3_Review_Sheet_Few_Shot.html. Use these existing assigned
review sheets; do not create duplicate ratings. The old 54-question comparison and
its ratings are archived and are not current human ratings. The Section 6 report's
LLM-comparison page remains pending the team's completed reviews.

## Review changes, 9 December 2026

A review of the Section 2 retrieval layer on the Windows checkout with a local Neo4j copy of
the Milestone 2 graph. The graph and its schema were not changed; every query is read-only.

**What was checked.** All 52 queries (49 chat, 3 pre-race) were audited against the live
schema: every relationship direction matches, none can write, every one ends in LIMIT, every
returned column is named and every parameter is declared. User text is never formatted into
Cypher; queries run only through `GraphClient.run` with parameters. The assignment's own
example questions were run through the pipeline (no language model) and compared with numbers
computed separately from the Milestone 2 CSV files: 8 of 8 match, including Leclerc 2022
(11 podiums), Williams 2014-2021 (266 of 320 classified), Norris v Ricciardo at McLaren
(32 to 12 in 44 shared races), Monza 2021 (Bottas +16 places) and Hamilton at Silverstone
before 2020 (13 starts, 6 wins, after asking Lewis or Duncan).

**Problem found: non-F1 questions that name a country were answered.** "What is the capital
of France?" returned a list of French circuits (also Italy, Spain, "president of Brazil",
population, currency). Cause: the out-of-scope gate (`outside_f1` in
`understanding/intents.py`, shared by both classifiers) treated any named country as an F1
entity, so the question never counted as unrelated to F1. Five more questions ("How tall is
Max Verstappen?", Champions League, World Cup, language of Brazil) asked for clarification
instead of being refused.

**Fix (`understanding/intents.py` only).**
- A country or nationality alone no longer counts as F1 evidence (`WEAK_ENTITY_KINDS`). The
  question needs another sign: a driver, team, circuit, race, season, or an F1 word.
- `OUT_OF_SCOPE_CUES` gained general-knowledge and other-sport cues (capital of, president,
  prime minister, population, currency, what language, how tall, weight, FIFA, World Cup,
  Champions League, Premier League, football, soccer, NBA, NFL, Olympics, jokes).
- `F1_WORDS` now accepts the plural "grands prix". A control question ("How many Grands Prix
  were held in Japan?") caught this regression before it was kept.

| Check | Before | After |
|---|---|---|
| Out-of-scope probes refused (26) | 14 | 26 |
| In-scope controls unchanged (12) | 12 | 12 |
| Assignment examples matching CSV numbers (8) | 8 | 8 |
| Backend QA (48 cases, 52 turns) | 48 / 48 | 48 / 48 |
| Test suite (MS2_DATA_DIR set, nothing skipped) | 550 passed | 608 passed |
| 74-question classifier set (seen questions) | stored 8 Dec run: rules 72, embeddings 68 | rules 74, embeddings 69 |

The classifier "before" is the 8 December stored run, not a run made just before this fix,
so its improvement cannot be credited to this change alone; nothing got worse. The probe
questions were written after the failures were seen, so they are a regression set, not an
unseen benchmark. As a separate check, 19 general-knowledge questions not used while fixing
were run: 18 refused; "Which country is Monaco in?" returned the Monaco circuit profile,
which is reasonable.

**Windows fixes (no behaviour change on Linux or macOS).**
- `scripts/evaluate_llm.py` imported `fcntl`, which Windows lacks, so it and its test module
  failed to import (13 setup errors in the 8 December run). The lock now uses `fcntl` where it
  exists and `msvcrt` otherwise (`lock_exclusive`); the concurrency test uses the same helper.
- `understanding/issues.py` and `understanding/embeddings.py` read JSON with the system
  default encoding; they now read UTF-8. One log test read a UTF-8 file with the default
  encoding and failed; it now says UTF-8.
- Other scripts write and read files with the default encoding. Run them with
  `PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8 = "1"`).
- The 53 skipped tests compare queries with the Milestone 2 CSV files. Set `MS2_DATA_DIR` to
  the folder holding the CSVs (the default is `../ACL-MS2/data`) to run them.

The 8 December report records 43 of 48 QA cases passing and 4 test failures. On 9 December
all 48 cases and all tests passed with a freshly built local database. The cause of the
difference was not investigated.

**Recorded limitations, not fixed.**
- A nationality plus "won" ("Which Brazilian drivers won a race?") returns the plain driver
  list; the "won" part is ignored.
- Only 13 of 52 queries return graph data for the subgraph drawing. 25 list-style queries have
  none (a driver's race-by-race results, recorded issues, season winners, a driver's teams,
  a team's drivers, drivers for both teams, pit stops in a race, and others). Totals,
  averages and rankings are shown as values.
- The explanation uses 2 of the 3 pre-race queries. `T_pre_constructor_reliability` is unused
  because the saved reference records hold no constructor id.
- `T_issue_comparison` declares one unused parameter (`issue_families`); harmless.
- "Who won the 2025 Australian Grand Prix?" gives the no-data reply, not a refusal. Both are
  accepted in the probe set.
- Open for the "at least 6 new intents" rule: only race and circuit facts, qualifying, pit
  stops and recorded issues are clearly new compared with the five Milestone 2 queries.
  Confirm with the TA whether out-of-scope and prediction count.

**Values written into the code or probe file** (not changed yet): `FIRST_YEAR`/`LAST_YEAR`
(1950, 2024) in `entities.py`; `s.year >= 2006` in `T_driver_q3`; coverage years in template
scope notes (pit stops 2011, fastest laps 2004, Q3 2006, points rules 1979 and 1991; the first
four were checked against the graph on 9 December and are correct); expected numbers in
`eval/retrieval_probes.json`; a default model list in `app.py` used when `LLM_MODELS` is empty.
A scan of `src/` found no driver, team, circuit or race name and no entity id in the code
(one example name, "Norris", appears in a comment).

**Repository problem to fix before submission.** The root `.gitignore` contains `data`, which
also hides `graph-rag/data/` (aliases, gazetteer, issue statuses, intent examples, embedding
settings). A fresh clone then has no lookup files and chat fails. Change the rule to `/data`
and commit the six JSON files.

**Rerun the review** (new folder each time; existing results are never overwritten):

```powershell
$env:PYTHONUTF8 = "1"
uv run python graph-rag/scripts/review_retrieval.py --output graph-rag/eval/results/retrieval_review_<date> --label "<note>"
```

Questions are in `eval/retrieval_probes.json`. Do not edit the saved `_before` and `_after`
folders.

## Remaining work: Parts 4–6

**Parts 4 and 5 can start/continue now. They do not need to wait for report assembly.**
Agree actual ownership within the team; the assignment's owner table and the team's
working allocation may differ. Everyone must explain the whole question flow.

| Part | Required remaining actions |
|---|---|
| 4: prediction/explanation | Load saved MS1 model and preprocessing without retraining. Compute features with original leakage rules. Validate manual input types/ranges/units/help. Show probability/class using MS1 threshold. Compute live local SHAP/LIME; explain strongest positive/negative contributions, global findings and earlier graph facts without claiming causation or inventing facts. Include at least five explanation cases, one predicted podium and one predicted non-podium. |
| 5: Streamlit integration | Chat history/clarification controls, per-user Session, two labelled model answers, cache display, Cypher/parameters/raw rows, graph drawing/node/edge/statement views, refusal without trace and fixed API error plus fallback. Prediction view: chat prefill/manual entry, editable gray defaults, validation, Predict button, probability/class/known actual finish, local plot and explanation. |
| 6: evaluation/report/submission | Final question/label review (at least 50 intent questions/four per intent; at least 30 QA items with required boundaries; four genuinely different questions per intent). Two raters' by-hand fluency/causal scores and correctness/faithfulness review. Three-model and zero-/few-shot tables, refusal, explanation fidelity, latency/tokens, stage-grouped errors, architecture/intent tables, improvements/limitations. A controlled before/after improvement with both measurements. Finish README and submission procedure. |

Parts 1–3 follow-up work still owed for final delivery:

1. Review final question wording/coverage after integration; distinguish development
   examples/seen regressions from evaluation. Coordinate distinct prediction scenarios.
2. Resolve uncertain gold/context and rating items. The spec says two raters and scores
   filled by hand; it does not explicitly say independent/human. Existing AI sheets
   alone do not demonstrate by-hand scoring. Keep failed calls unscored and disclose
   uncertain-item denominators and AI provenance.
3. Run/rate the prompt improvement in a new controlled comparison with the chosen
   baseline's same models/questions/rows; retain zero-/few-shot results. Passing unit
   tests is not the after answer-quality measurement. Later final integrated QA on
   revised questions serves a different purpose from this controlled comparison.
4. Investigate OpenRouter completion rate separately if improving it: 25 incomplete
   responses (13 explicitly length-limited), one connection failure, one timeout.
   Test output budget/settings in a new run; never alter the frozen baseline/failures.
5. Integrate and demonstrate complete user journeys, then assemble the report. There
   is no assignment accuracy threshold, but integration/design/functionality and the
   measured improvement attempt must be demonstrated honestly.

The final README must explain how to run the app/report and compute pre-race features,
state the unchanged graph schema and refused question kinds. Submit the GitHub
repository on branch Milestone3 through the assignment form; keep it private until
making it public in the first five minutes of evaluation as instructed. Verify a
fresh checkout before submission. Model weights, schema changes, extra intents or
additional API providers are not needed merely to complete this handoff.
