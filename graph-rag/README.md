# Formula 1 Graph-RAG Assistant — Milestone 3

Answers F1 questions using the unchanged Milestone 2 Neo4j graph. The language
model words retrieved facts; it never writes Cypher. Prediction requests return
available prefill for the teammate's saved Milestone 1 model.

**Start here:** [team handoff](docs/handoff.md). It is the single active document
for Parts 1–3, the integration API, file purposes, preserved evidence and remaining
Parts 4–6 work. The backend is reviewed; prediction/UI integration and final
measurement/report work remain. The dashboard scaffold lives at `../app.py`.

## Setup

1. Use Python 3.12+ and uv. The workspace root owns the single lockfile and shared `.venv`. Always sync all workspace packages so the notebook, dashboard, and Graph-RAG dependencies stay installed together:

   ```bash
   cd ..
   uv sync --locked --all-packages --python 3.12
   ```

2. On first setup only, copy .env.example to .env if .env does not already exist.
   Keep existing credentials; never overwrite or commit .env. Configure Neo4j and
   the selected model/provider keys. The example lists the three selected models.
3. Start your existing Neo4j database and leave it running. Reuse the populated
   graph; starting the server does not populate an empty database.

## Run and verify

```bash
.venv/bin/python -B -m pytest -q
```

Current reviewed suite: 540 passing tests, grouped under tests/part1, part2 and
part3. Graph checks are read-only; model tests simulate HTTP and do not spend quota.
To check just one part, append its tests/partN folder to the command.

CLI demonstration (uses live providers if configured):

```bash
.venv/bin/python -B scripts/demo.py "How many podiums did Leclerc get in 2022?" "And in 2020?"
```

Messages in one command share a session. Repeat --model provider:model-id to select
models. INTENT_CLASSIFIER=embedding selects the local neural alternative; rules is
the default. First use of embeddings may download BAAI/bge-small-en-v1.5 into the
ignored local cache. [API and UI integration](docs/handoff.md#integration-api).

Without a configured/working model key, the app returns API connection error plus
a direct reading of graph facts. This assignment-required fallback does not call
another model. [Part 3 behavior](docs/handoff.md#part-3-grounded-answers).

## Human review sheet

Open [Milestone_3_Review_Sheet.html](docs/Milestone_3_Review_Sheet.html) in a browser.
Select ratings and enter notes for each response; the sheet autosaves in that
browser. Download the completed review as JSON or CSV, or print/save it as PDF.

## Local Neo4j setup

Use Neo4j Desktop's neo4j database, not system. Set these in ignored .env:

```dotenv
NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USERNAME=neo4j
NEO4J_DATABASE=neo4j
NEO4J_PASSWORD=
```

For an empty local database only, reuse the original sibling MS2 importer:

```bash
.venv/bin/python -B scripts/import_local_graph.py
```

With a blank password, the helper prompts with hidden input and saves it to ignored
.env after connection. It refuses cloud destinations and system, and imports the
unchanged ../ACL-MS2/Create_kg.py with local credentials in memory. Use --ms2-dir
/path/to/ACL-MS2 if necessary; the nine original CSVs must be available. The recorded
local import verified 51,113 nodes and 163,510 relationships. Do not re-import merely
to run a review/test. MS1/MS2 are not copied into this project or edited.

## Project folders

| Folder | Purpose |
|---|---|
| src/acl_ms3/ | Understanding, retrieval, grounded answers, orchestration and logs |
| data/ | Six active lookup/configuration/development files |
| scripts/ | Eight setup/demo/probe/evaluation tools with distinct jobs |
| tests/part1, part2, part3 | Maintained bug regressions grouped by part |
| eval/ | Four draft question/conversation sets and retained evaluation evidence |
| docs/handoff.md | One current team reference; old documents are archived |

No additional script/data merging was justified: these files have distinct consumers.
[File purposes and commands](docs/handoff.md#files-and-commands).
Older experiments/documents are in verified ZIPs, retaining paths and hashes.
[Evidence and recovery](docs/handoff.md#evidence-and-archives).

## Scope and remaining submission work

The MS2 graph schema is unchanged. Query values are parameterized and reads are
bounded. The graph ends in 2024; qualifying coverage is incomplete, pit data starts
in 2011 and fastest-lap rank in 2004. Grand Prix point sums are not official standings.
[Retrieval definitions and limits](docs/handoff.md#part-2-graph-retrieval).

Refused topics include sprints, official standings, lap-by-lap times, practice,
tyre strategy, weather, safety cars/red flags, penalty causes, engine suppliers,
salaries/contracts/news, team radio, circuit length, database metadata and unrelated
subjects. Recorded issue labels such as tyre/engine problems remain supported;
unusual wording may ask for rephrasing. Unsupported filters/operations are explained.

Before final submission, the prediction owner must document the pre-race feature
computation here; the integration/report owners must add final app/report run
instructions. Work on branch Milestone3, keep the repository private until the
required evaluation-time visibility change, and use the assignment's submission
procedure. [Remaining Parts 4–6 work](docs/handoff.md#remaining-work-parts-46).

## Final Section 6 test sets

[Final questions](eval/qa_final_questions.json) contains 30 QA cases covering all eight graph question families, with ambiguous names, follow-ups, refusals and empty results, plus five named podium explanation cases. The QA evaluator uses live Neo4j reference rows and starts a fresh session for each case. The older 48-case regression set is available through `--questions graph-rag/eval/qa_questions.json`.

[Open the test-set PDF](docs/Milestone_3_Test_Sets.pdf) or [inspect the saved results](eval/results/final_test_set_2026_12_10). To reproduce from the repository root in PowerShell, choose a new output directory:

```powershell
$runDir = "graph-rag/eval/results/final_test_set_rerun"
uv run python graph-rag/scripts/evaluate_qa.py --output $runDir
uv run python graph-rag/scripts/evaluate_final_podium.py $runDir
uv run python graph-rag/scripts/compare_final_qa.py $runDir groq:openai/gpt-oss-120b gemini:gemini-3.5-flash-lite openrouter:nvidia/nemotron-3.5-lightning:free
uv run --with reportlab python graph-rag/scripts/render_final_test_sets.py $runDir "$runDir/Test_Sets.pdf"
```

The third command makes separate provider calls on all 46 turns, including turns the app normally handles locally. Repeat that command to resume missing replies. The podium replay checks model predictions and SHAP against the final specification and includes the archived three-model explanations for the same inputs. Provider wording can vary between runs.
