# Part 1 evaluation baseline — 29 November 2026

Fresh wording was frozen before inference. The 70 questions cover all 14 labels, five per label and at least four question types per label. No exact normalized/masked wording overlaps the 90 development cases or the embedding examples. Semantic overlap is expected because the capabilities are the same.

**Limitation:** the same assistant authored the implementation and this set after reading the code. This is a fresh, untuned evaluation snapshot, not a blind externally authored benchmark. Youssef/team should review the gold labels before submission. Neither classifier, its examples, nor its thresholds was changed after observing these results.

## Classifier results

Clarifications count as incorrect intent decisions for these 70 explicitly labelled questions. They are also reported separately from wrong accepted labels.

| Method | Correct | Accuracy | Wrong accepted label | Asked to rephrase |
|---|---:|---:|---:|---:|
| rules | 66/70 | 94.3% | 1 | 3 |
| embedding | 56/70 | 80.0% | 3 | 11 |

| Expected family | Rules correct | Embeddings correct |
|---|---:|---:|
| driver_stats | 5/5 | 4/5 |
| constructor_stats | 5/5 | 2/5 |
| head_to_head | 5/5 | 4/5 |
| race_result | 5/5 | 5/5 |
| circuit_info | 5/5 | 5/5 |
| qualifying_grid | 5/5 | 4/5 |
| pit_stops | 5/5 | 5/5 |
| season_overview | 4/5 | 3/5 |
| driver_info | 5/5 | 4/5 |
| constructor_info | 4/5 | 4/5 |
| records_rankings | 4/5 | 4/5 |
| dataset_stats | 5/5 | 3/5 |
| podium_prediction | 5/5 | 5/5 |
| out_of_scope | 4/5 | 4/5 |

## Pipeline and conversation checks

The single-question pipeline check requires the expected intent, status and template, plus nonempty rows for answers. It does **not** certify factual answer correctness, every filter, full result coverage, or LLM faithfulness. Classification and query selection are different measurements.

| Method | Single-question outcomes matched | Whole conversation sequences matched |
|---|---:|---:|
| rules | 60/70 | 9/10 |
| embedding | 48/70 | 8/10 |

Conversation checks include a missing season, ambiguous surname, year replacement, topic switching, unsupported detour, missing comparison partner, partial prediction prefill, historical podium lookup, stale follow-up, and wrong clarification reply type. A sequence passes only if every expected turn passes. Separate fresh sessions are used for each case and classifier.

## Confirmed implementation gaps to address next

Failures were inspected against their question meanings and code, rather than relabelled to match predictions. The JSON stage field identifies the first visible failure, not necessarily its root cause.

| Evidence | What happened | Area to fix |
|---|---|---|
| P1-009 | Driver contribution wording selected team totals instead of the driver points split | Router wording |
| P1-018; embedding P1-051 | “their” referring to drivers named within the same sentence was treated as a reference to cached driver/team context | Pronoun/entity handling |
| P1-019 | “Give the date and round number” selected race classification | Router wording |
| P1-027 | A named-race Q1/Q2/Q3-times request selected the cross-race Q3-count query, then rejected its Grand Prix filter | Router precedence |
| P1-040 | “primary team changed” is missed by rules and unsupported by the router even when embeddings find the family | Classifier and router wording |
| P1-058 | “earliest year with qualifying data” selected general season coverage rather than table coverage | Router wording |
| P1-059 | Status-search extraction captured “word” instead of “accident”, resulting in no rows | Entity extraction |
| P1-050 | Rules treated a team’s first entry as performance statistics | Classifier boundary |
| P1-051 | Rules missed a ranking request phrased “top five” | Classifier wording; also review spoken-number extraction |
| P1-066 | “Who supplies the engine” was not recognized as an unsupported supplier topic | Shared unsupported-topic wording |
| CHAT-06 | Rules treated a comparison with a missing second driver as one-driver statistics | Classifier boundary |

Embedding errors include routing a constructor’s yearly points to head-to-head, a season points leader to driver statistics, and a driver’s debut/last race to prediction. These are genuine wrong labels, separate from low-margin rephrasing requests. The current thresholds remain unchanged.

## Every classifier error

| Method | ID | Expected | Predicted | Question |
|---|---|---|---|---|
| rules | P1-040 | season_overview | rephrase | Show the drivers whose primary team changed between 2018 and 2019. |
| rules | P1-050 | constructor_info | constructor_stats | In which season did Red Bull first enter a race? |
| rules | P1-051 | records_rankings | rephrase | Rank the top five drivers by their total F1 wins. |
| rules | P1-066 | out_of_scope | rephrase | Who supplies the engine used by McLaren? |
| embedding | P1-004 | driver_stats | rephrase | Break Fernando Alonso's points down by season. |
| embedding | P1-006 | constructor_stats | rephrase | For 2018, give the points total earned by Renault. |
| embedding | P1-007 | constructor_stats | rephrase | What classified-finish rate did Sauber achieve between 2010 and 2013? |
| embedding | P1-010 | constructor_stats | head_to_head | Give McLaren's points totals year by year from 2018 to 2020. |
| embedding | P1-013 | head_to_head | rephrase | In 2022, which of Charles Leclerc and Carlos Sainz started ahead of the other more often? |
| embedding | P1-028 | qualifying_grid | rephrase | During 2016, how many pole positions did Nico Rosberg take? |
| embedding | P1-037 | season_overview | rephrase | Which race was round 8 in 2018? |
| embedding | P1-038 | season_overview | driver_stats | Name the driver who led the Grand Prix points totals for 2009. |
| embedding | P1-045 | driver_info | podium_prediction | Give Kimi Raikkonen's debut race and last race. |
| embedding | P1-048 | constructor_info | rephrase | Name the drivers who raced for Renault during 2019. |
| embedding | P1-053 | records_rankings | rephrase | Give the all-time driver leaderboard for race starts. |
| embedding | P1-056 | dataset_stats | rephrase | Give the total number of driver records stored in the database. |
| embedding | P1-060 | dataset_stats | rephrase | List the years represented in the knowledge graph. |
| embedding | P1-066 | out_of_scope | rephrase | Who supplies the engine used by McLaren? |

## Evidence and reproduction

Inputs and expected labels: `eval/part1_questions.json`, `eval/part1_conversations.json`. The baseline folder contains immutable input copies, a pre-inference source/data hash manifest, `report.json` with per-case/per-turn decisions, `question_results.csv`, and confusion matrices (expected rows, predicted columns, including a clarification column).

```bash
.venv/bin/python scripts/evaluate_part1.py --output eval/results/new_part1_run
```

Output must be a new directory. The cached embedding model is used. Local Neo4j operations are read-only; no LLM or prediction model is called. Model initialization is not included in per-question classification timing; this is not a latency benchmark.

## Decision and next work

Keep rules as the current default: this snapshot supports that provisional choice. Preserve both required classifiers. Review gold labels with the team, then address shared extraction/router errors first using separately marked development regressions. Do not lower embedding thresholds merely to increase acceptance. If these questions inform tuning, any later rerun is a seen-set regression result, not fresh unseen performance; keep the baseline and use another untouched set for a fresh evaluation.

MS1, MS2, the graph and runtime classifier code were unchanged during this evaluation. Qualifying-format refinements and spelling correction remain deferred.
