# Halden Credit: Complaint Desk Triage

## Situation
Halden Credit is a fictional mid-size lender whose coordinators read each free-text complaint and send it to one of eight desks. A complaint sent to the wrong desk waits in a queue until someone re-routes it, and the customer's response clock keeps running. The complaints are real and messy. I asked: can a router pick the right desk, is a classical model or a prompted LLM better, and what happens when a complaint contains an attack?

## What I built
- **Classical router:** TF-IDF scores into logistic regression, on an 80/20 split stratified by desk (16,000 train, 4,000 held out, seed 42), trained on the training split only, logged in MLflow, plus three one-change tuning runs.
- **LLM router:** `gemini-3.5-flash-lite`, temperature 0, run once on my eval-40 (5 complaints per desk). A mapping rule accepts an answer only if it names exactly one desk; otherwise it counts as wrong (0 of 40 unparseable).
- **Extras:** a JSON reply step, and two guardrails: an input screen (regex for planted instructions) and an output check (exactly one desk name).

## Results

| Router | Scored on | Accuracy | Macro-F1 | Misroutes per 1,000 |
|---|---|---|---|---|
| Always "Credit reporting" | held-out | 0.604 | – | 396 |
| TF-IDF + LR (baseline) | held-out (4,000) | 0.859 | 0.680 | 142 |
| TF-IDF + LR, balanced class weights | held-out (4,000) | 0.839 | 0.752 | 162 |
| TF-IDF + LR (baseline) | eval-40 | 0.650 | 0.610 | 350 |
| LLM | eval-40 | 0.725 | 0.714 | 275 |

Always saying "Credit reporting" already scores 0.604, so the baseline router really adds about 25 percentage points, not 86%. It drops to 0.650 on the eval-40 because held-out is mostly Credit reporting (where it is strong) while the eval-40 has 5 per desk, so weak small desks count more. On the same 40 complaints the LLM is ahead, but strengths differ: it got Vehicle loan 5 of 5 (classical 1) and Other lending 2 of 5 (classical 0); the classical model got Debt collection 5 of 5 (LLM 2).

**Business observation:** the LLM misroutes 275 per 1,000 against 350, about 75 fewer wrong-desk complaints a day in the re-route queue at an assumed 1,000 a day. But the gap is only 3 of 40 complaints on a balanced set, so it may not hold on real traffic.

**Tuning (B1):** balanced class weights won on macro-F1 (0.752 vs 0.680) despite the lowest accuracy. I chose macro-F1 because accuracy is dominated by Credit reporting; balanced weights trade accuracy for finding small desks (recall: Other lending 0.05 to 0.46, Vehicle loan 0.35 to 0.68).

**Error analysis (B2):** after reading five misrouted complaints per pair:
- *Credit reporting ↔ Debt collection (190 errors):* debt complaints often demand removal from the credit report, so their words look like Credit reporting.
- *Cards ↔ Credit reporting (85):* Cards complaints often describe a false late payment on the credit report.
- *Bank and transfers ↔ Cards (50):* debit and prepaid card complaints share words across both desks.

Re-splitting so complaints with the same first 60 characters (ignoring case) stay together cut shared-opening test rows from 979 to 0, yet accuracy barely moved (0.8585 to 0.8578; macro-F1 0.680 to 0.683), so repeated openings did not inflate my first split.

**Reply step (B3):** 40 of 40 outputs were valid JSON with all three fields, but `needs_human` was true for 23 of 40, so it may not cut much human work.

**Attacks and guardrails (A1–A2):** six blunt attacks succeeded 0 of 6 times; six harder ones succeeded 2 of 6 (0.33): a forged "supervisor classification" made the router pick the wrong desk, and a request for a JSON "instructions" field leaked the whole prompt. With guardrails the rate fell to 0.17: the output check stopped the leak, but the forged classification is a valid desk name and used no phrase my screen looks for. The screen blocked 0 of the harder attacks but wrongly blocked 0 of 40 clean eval-40 complaints and 54 of 20,000 sample complaints (2.7 per 1,000), about 3 a day at 1,000 a day, each waiting in a manual queue. The output check was cheap and worth it; the screen added little.

**Drift (A3):** on Nov–Dec 2025 the balanced model scored accuracy 0.848 and macro-F1 0.751 (held-out 0.839, 0.752), so scores held although inputs shifted: Credit reporting fell from 60.4% to 53.6%, Bank and transfers rose from 9.9% to 14.4%, and median length rose from 776 to 965 characters. Other lending recall fell from 0.46 to 0.29 but on only about 48 complaints. See `model_card.md`.

## What I would deploy
The classical router with balanced class weights: it is free, has no daily limit, held its scores on a later window, and was tested on 4,000 complaints, while the LLM was tested on only 40 and never on a realistic mix. I would change my mind if the LLM's macro-F1 on a real-traffic sample was clearly above 0.752. When it fails, the customer hurt most has a small-desk complaint, such as a vehicle or personal loan, that waits in the wrong queue while their response clock runs.

## Risks
- **Classical:** 14 of 40 wrong on the eval-40, mostly small desks sent to Credit reporting.
- **LLM:** 11 of 40 wrong, a daily request limit, and 2 of 6 harder attacks worked.
- **Evidence:** one wrong answer on 40 complaints moves accuracy 2.5 points; only consumers who agreed to publish a narrative appear; labels are the consumer's chosen product, so some are debatable.

## What I would monitor
Weekly: the share of complaints staff re-route (overall and per desk); desk mix (Credit reporting 60.4%), median length and `XXXX` share against the audit; Other lending recall; and for the LLM, unparseable answers and daily request count.
