| Sheet / rater | Model | Correct (Q1-32) | Faithful (Q1-32) | Mean fluency (Q1-32) | Causal flags (Q1-32) | Pred. correct (Q37-40) | Fidelity (Q37-40) | Pred. causal | Refusal Q33-36 |
|---|---|---|---|---|---|---|---|---|---|
| zero / Naggar | groq | 32/32 | 32/32 | 4.94 (n=32) | 1/32 | 4/4 | 4/4 | 0/4 | app 4/4 |
| zero / Naggar | gemini | 32/32 | 32/32 | 4.84 (n=32) | 0/32 | 3/4 | 3/4 | 0/4 | app 4/4 |
| zero / Naggar | openrouter | 31/31 | 32/32 | 4.47 (n=32) | 2/32 | 4/4 | 4/4 | 0/4 | app 4/4 |
| zero / Hamza | groq | 32/32 | 31/32 | 4.97 (n=32) | 0/32 | 4/4 | 4/4 | 4/4 | app 4/4 |
| zero / Hamza | gemini | 32/32 | 32/32 | 4.94 (n=32) | 0/32 | 4/4 | 4/4 | 4/4 | app 4/4 |
| zero / Hamza | openrouter | 31/32 | 31/32 | 4.84 (n=32) | 0/31 | 4/4 | 4/4 | 4/4 | app 4/4 |
| few / Kareem | groq | 32/32 | 32/32 | 4.75 (n=32) | 1/32 | 4/4 | 3/4 | 1/4 | model 4/4 |
| few / Kareem | gemini | 32/32 | 31/32 | 4.09 (n=32) | 0/32 | 4/4 | 4/4 | 0/4 | model 4/4 |
| few / Kareem | openrouter | 32/32 | 31/32 | 4.34 (n=32) | 0/32 | 4/4 | 4/4 | 0/4 | model 3/4 |

Agreement between the two zero-shot raters (same answers):

| Measure | Items both rated | Exact agreement | Cohen kappa |
|---|---|---|---|
| C | 107 | 105/107 (98%) | -0.01 |
| F | 108 | 105/108 (97%) | -0.01 |
| Fl | 112 | 80/112 (71%); within 1 point 111/112 | 0.14 |
| Ca | 111 | 96/111 (86%) | -0.05 |
| AH | 4 | 4/4 (100%) | nan |
| Fid | 12 | 11/12 (92%) | 0.00 |

Disagreements (question, model, rater 1, Hamza):

- **C** (2): Q32 openrouter 1/0; Q37 gemini 0/1
- **F** (3): Q24 groq 1/0; Q32 openrouter 1/0; Q37 gemini 0/1
- **Fl** (32): Q1 openrouter 5/4; Q2 openrouter 4/5; Q5 openrouter 5/4; Q7 openrouter 4/5; Q12 openrouter 4/5; Q13 openrouter 4/5; Q14 groq 4/5; Q14 openrouter 4/5; Q15 openrouter 4/5; Q18 gemini 4/5; Q18 groq 4/5; Q18 openrouter 4/5; Q19 gemini 4/5; Q19 openrouter 4/5; Q20 openrouter 4/5; Q21 openrouter 3/5; Q22 openrouter 4/5; Q25 gemini 4/5; Q29 openrouter 4/5; Q32 groq 5/4; Q32 openrouter 4/5; Q37 gemini 3/4; Q37 groq 5/4; Q37 openrouter 5/4; Q38 gemini 5/4; Q38 groq 5/4; Q38 openrouter 5/4; Q39 gemini 5/4; Q39 groq 5/4; Q39 openrouter 3/4; Q40 gemini 5/4; Q40 groq 5/4
- **Ca** (15): Q14 openrouter 1/0; Q16 groq 1/0; Q24 openrouter 1/0; Q37 gemini 0/1; Q37 groq 0/1; Q37 openrouter 0/1; Q38 gemini 0/1; Q38 groq 0/1; Q38 openrouter 0/1; Q39 gemini 0/1; Q39 groq 0/1; Q39 openrouter 0/1; Q40 gemini 0/1; Q40 groq 0/1; Q40 openrouter 0/1
- **Fid** (1): Q37 gemini 0/1