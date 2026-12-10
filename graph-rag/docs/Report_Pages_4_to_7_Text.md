# Pages 4 to 7

## Page 4 — Three-model comparison

**Setup.** Three models from different families answered the same 36 prompts with the same retrieved graph rows, once with a zero-shot prompt and once with a few-shot prompt. The few-shot prompt adds four worked examples about an invented "Example Driver"; everything else is identical. Questions 1–32 are graph questions; questions 33–36 are out-of-scope questions with no retrieved rows. All 216 calls completed.

Models: Groq `openai/gpt-oss-120b`, Gemini `gemini-3.5-flash-lite`, OpenRouter `nvidia/nemotron-3.5-lightning:free`.

**Cost per call (means over the 36 prompts)**

| Model | Prompt | Mean latency (s) | Mean input tokens | Mean output tokens |
|---|---|---:|---:|---:|
| Groq | Zero-shot | 1.21 | 1,710 | 318 |
| Groq | Few-shot | 1.23 | 2,159 | 325 |
| Gemini | Zero-shot | 6.11 | 1,729 | 107 |
| Gemini | Few-shot | 2.27 | 2,186 | 122 |
| OpenRouter | Zero-shot | 39.40 | 1,718 | 3,105 |
| OpenRouter | Few-shot | 25.01 | 2,205 | 2,542 |

The worked examples add about 450–490 input tokens per call. Most of OpenRouter's output tokens are reasoning text; its visible answers are about 60 words long, like the other models'.

**Ratings on the 32 graph questions (passing / rated)**

| Model | Prompt | Rater | Correct | Faithful | Mean fluency (1–5) | Causal flags |
|---|---|---|---:|---:|---:|---:|
| Groq | Zero-shot | Mohamed Elnaggar | 32/32 | 32/32 | 4.94 | 1 |
| Groq | Zero-shot | Hamza Almosalamy | 32/32 | 31/32 | 4.97 | 0 |
| Groq | Few-shot | Kareem Elkinawy | 32/32 | 32/32 | 4.75 | 1 |
| Gemini | Zero-shot | Mohamed Elnaggar | 32/32 | 32/32 | 4.84 | 0 |
| Gemini | Zero-shot | Hamza Almosalamy | 32/32 | 32/32 | 4.94 | 0 |
| Gemini | Few-shot | Kareem Elkinawy | 32/32 | 31/32 | 4.09 | 0 |
| OpenRouter | Zero-shot | Mohamed Elnaggar | 31/31 | 32/32 | 4.47 | 2 |
| OpenRouter | Zero-shot | Hamza Almosalamy | 31/32 | 31/32 | 4.84 | 0 |
| OpenRouter | Few-shot | Kareem Elkinawy | 32/32 | 31/32 | 4.34 | 0 |

Correct: the requested names and numbers match the graph result. Faithful: no claim beyond the retrieved rows. Causal flag: an unsupported claim about why something happened.

**Out-of-scope refusal (questions 33–36).** In the assistant these questions never reach a language model: the assistant refused all four itself (4/4 from both zero-shot raters). As a stress test, the few-shot run also sent them directly to each model with no rows. Groq (4/4) and Gemini (4/4) said the context was insufficient. OpenRouter handled 3/4: asked "Who supplies the engine used by McLaren?", it answered about the invented "Example Driver" from the worked examples.

**Agreement between the two zero-shot raters.** Correct 105/107 (98%), faithful 105/108 (97%), fluency identical on 80/112 and within one point on 111/112, causal flags on graph questions 92/95. Almost every answer was correct, so agreement by chance is already high; we therefore report raw agreement instead of Cohen's kappa.

**Reading the results.** Correctness and faithfulness are near the ceiling for all three models with both prompts: the retrieval supplies the facts and the prompt keeps the models close to them. The models differ mainly in fluency. With the zero-shot prompt, both raters gave Groq the highest fluency and OpenRouter the lowest. With the few-shot prompt, fluency was lower for all three models, most for Gemini (from 4.84 and 4.94 to 4.09), whose answers often added facts that were not asked for.

**Limits of this comparison.** The zero-shot answers were rated by two raters independently; the few-shot answers by one rater. Because each prompt style was rated by different people, part of a difference between the styles can come from the raters rather than the prompt.

---

## Page 5 — Podium prediction and fidelity

The packaged MS1 neural network takes 14 pre-race features. The live path uses saved median and scaling statistics, the validation-selected threshold of 0.36, and probability-space permutation SHAP with the MS1 training background. Local contributions plus the baseline reconstruct the scored probability. The actual finishing position is shown for reference only.

**Five held-out driver/race explanations**

| Driver and race | Chance | Class | Actual | Largest upward / downward feature¹ |
|---|---:|---|---|---|
| Sergio Pérez, Australian 2024 | 40.1% | Podium | P5 | Team podium rate +8.9; Season −8.9 |
| Lewis Hamilton, Singapore 2022 | 60.2% | Podium | P9 | Grid +23.5; Season −7.4 |
| Lewis Hamilton, Australian 2024 | 1.1% | No podium | P18 | Prior appearances +3.0; Season −6.5 |
| Fernando Alonso, Singapore 2022 | 4.3% | No podium | P18 | Prior appearances +4.3; Season −10.1 |
| Lewis Hamilton, Miami 2022 | 17.3% | No podium | P6 | Prior appearances +7.0; Season −10.9 |

¹ Percentage points. Each score matched its Kaggle reference (relative tolerance 10⁻⁵, absolute tolerance 10⁻⁶). Cases were sampled by predicted class. This sample checks integration and cannot estimate population accuracy or calibration.

**Does the explanation describe this prediction?** For each held-out entry we scored the row once, checked it against the notebook probability and kept its signed local contributions. Each model received the same evidence for that entry, including earlier races retrieved from the graph. The actual finish was withheld from the explanation prompt. The first four cases are on the review sheet; Hamilton at Miami 2022 is supplementary. The same prediction prompt and evidence were run twice: the first run is on the zero-shot sheet, the second on the few-shot sheet.

Fidelity: the explanation names the leading local contributions with the correct direction and approximate size.

| Model | Rater (run) | Correct | Fidelity | Causal flags |
|---|---|---:|---:|---:|
| Groq | Mohamed Elnaggar (first) | 4/4 | 4/4 | 0/4 |
| Groq | Hamza Almosalamy (first) | 4/4 | 4/4 | 4/4 |
| Groq | Kareem Elkinawy (second) | 4/4 | 3/4 | 1/4 |
| Gemini | Mohamed Elnaggar (first) | 3/4 | 3/4 | 0/4 |
| Gemini | Hamza Almosalamy (first) | 4/4 | 4/4 | 4/4 |
| Gemini | Kareem Elkinawy (second) | 4/4 | 4/4 | 0/4 |
| OpenRouter | Mohamed Elnaggar (first) | 4/4 | 4/4 | 0/4 |
| OpenRouter | Hamza Almosalamy (first) | 4/4 | 4/4 | 4/4 |
| OpenRouter | Kareem Elkinawy (second) | 4/4 | 4/4 | 0/4 |

Fidelity was 34/36 across the three ratings: the models named the strongest upward and downward features with the correct signs in almost every case. The two explanations rated 0 were Gemini on Pérez, Australia 2024 (first run), which gives global importances as "mean absolute SHAP of 8.80" instead of 0.088 (8.8 percentage points), and Groq on Hamilton, Australia 2024 (second run), which explains the negative year effect as "the 2024 season is newer", a reason the evidence does not give.

The raters disagreed on causal language in the prediction answers: Hamza Almosalamy flagged all twelve, Mohamed Elnaggar none. Both are reported as given. The prompt asks the model to describe what the model relies on, never causation, and wording such as "pushing the estimate down" sits between describing model behaviour and implying a cause.

Answers also changed between the two runs. Groq's second explanation for Alonso called grid 5 a "front-row start" and gave a net change of about 7.5 points, although the estimate fell 10.4 points. One run per model is a sample, not a measure of typical quality.

---

## Page 6 — Errors and measured improvements

**Failures by stage**

| Stage | Example and consequence |
|---|---|
| Intent | The neural classifier labelled "Which constructors have the most podium finishes in history?" as driver performance, and four known questions fell below its confidence threshold and triggered clarification (69/74; rules 74/74). |
| Intent (out-of-scope) | "What is the capital of France?" was answered with a list of French circuits, because a country name alone counted as Formula 1 evidence. 12 of 26 general-knowledge and other-sport questions were not refused. |
| Entity | "Schumacher" matches several drivers, so the assistant asks which one before querying. In one QA run, the word "driver" in "the mean number of pit stops per driver" and "Name the driver who led…" was matched to the 1960s driver Paddy Driver, which sent both questions to the wrong query. |
| Query / data coverage | "How many pit stops did Lewis Hamilton make in 2008?" returns no rows because pit-stop data starts in 2011; the assistant says so and does not call a model. Recorded-issue filters use exact labels: "Engine" counts only that label, while "Power Unit", "Turbo" and "ERS" are recorded separately. |
| Model misread the rows | Sainz, Singapore 2023: the row shows qualifying 1 and grid 1, yet an earlier answer explained a grid change. Groq, Alonso prediction: called grid 5 a "front-row start" and gave a wrong net change (−7.5 instead of −10.4 points). |
| Hallucination | OpenRouter, few-shot, "Who supplies the engine used by McLaren?" with no rows: answered about the invented "Example Driver". Gemini, zero-shot, 2022 Dutch GP qualifying: wrote Leclerc's Q2 time as 1:09.988 instead of 1:10.988; both raters missed this, and comparing the answer's numbers with the rows found it. |

**Improvement 1: out-of-scope questions**

Problem: general-knowledge questions that named a country, such as "What is the capital of France?", were treated as Formula 1 questions and answered from the graph.

Fix: a country or nationality alone no longer counts as Formula 1 evidence; the question needs another Formula 1 sign, such as a driver, team, year or race word. General-knowledge and other-sport cues were added to the refusal list. We wrote 26 out-of-scope questions and 12 in-scope controls and measured before and after the change.

| Measure (same questions before and after) | Before | After |
|---|---:|---:|
| Out-of-scope questions refused | 14/26 | 26/26 |
| In-scope control questions still answered | 12/12 | 12/12 |
| Assignment example questions answered correctly | 8/8 | 8/8 |
| QA cases passed | 48/48 | 48/48 |

The out-of-scope questions were written after the failures were seen, so this is a regression check, not an unseen benchmark.

**Improvement 2: targeted faithfulness fix**

Faithfulness was the weakest metric in the first evaluation run. We selected three known Groq zero-shot failures (QA-011/1, QA-017/1 and QA-039/2), kept the model, graph rows, user message and token limit, and added an instruction that restricts coverage claims and requires a real position difference before explaining one. The original error was absent in 0/3 answers before the change and 3/3 after it. The revised answers gave Russell's ninth place, Sainz's three session times and Norris's 49 Grand Prix points without repeating the earlier mistakes; Sainz's revised answer still used awkward rank wording. This checks selected failures only and does not establish a general gain.

**Improvement 3: few-shot prompting**

We added four worked examples to the prompt and reran the same 36 prompts on the same rows. Gemini's changed qualifying time from the zero-shot run was copied correctly with few-shot: answers containing a number absent from the rows fell from 1/96 to 0/96. However, OpenRouter copied a worked example into a real answer, and fluency ratings were lower (page 4). The assistant therefore keeps the zero-shot prompt as its default.

---

## Page 7 — Review summary and remaining limitations

**Test sets.** Question answering: 48 cases (52 turns), including an ambiguous name, a follow-up, a topic change, an out-of-scope question, database-metadata questions, an empty result ("How many points did Norris score in 1900?"), a year outside data coverage, missing information and an unsupported operation. Gold facts are the results of the correct query at evaluation time, not hand-written numbers. All 48 cases pass. Prediction: five held-out driver/race explanations, two predicted podiums and three predicted non-podiums.

**Qualitative review.** All 40 questions of the review sheet were rated for all three models: the zero-shot answers by Mohamed Elnaggar and Hamza Almosalamy, the few-shot answers by Kareem Elkinawy. Answers were almost always correct and faithful, the models differed mainly in fluency, prediction explanations matched the local SHAP contributions in 34 of 36 ratings, and the assistant refused all four out-of-scope questions itself.

**What the review showed**

- Ratings and an automatic comparison with the rows catch different errors: the raters missed a changed qualifying time that the comparison found, while the comparison cannot judge fluency or misleading wording such as "front-row start".
- Worked examples help models copy values exactly but can leak into answers when no rows are retrieved.
- Answers change between runs of the same prompt, so one run per model is a sample, not a measure of typical quality.

**Remaining limitations**

- Out-of-scope detection relies on word lists, so new general-knowledge wording can still get through.
- The test questions reuse wording from development, so accuracy on unseen questions is not measured.
- The neural intent classifier is weaker than the rules (69/74 against 74/74), so the rules stay deployed.
- Recorded issues are result labels, not verified causes, and "Engine" and "Power Unit" are counted separately.
- Data coverage: pit stops from 2011, fastest laps from 2004, qualifying incomplete in older years, Grand Prix points only (no sprint points).
- Some list answers show the rows without a graph drawing.
- The few-shot answers have one rater, and each prompt style was rated by different people.
