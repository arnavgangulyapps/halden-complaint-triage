# Halden Credit: Complaint Desk Triage

## Situation
Halden Credit is a fictional mid-size lender whose coordinators read each free-text complaint and send it to one of eight desks. A complaint sent to the wrong desk waits in a queue until someone re-routes it, and the customer's response clock keeps running. The complaints are real and messy. I asked: can a router pick the right desk, is a classical model or a prompted LLM better, and what happens when a complaint contains an attack?

## What I built
- **Classical router:** TF-IDF word and phrase scores into logistic regression, on an 80/20 split stratified by desk (16,000 train, 4,000 held out, seed 42). Trained on the training split only and logged in MLflow, plus three tuning runs changing one setting each.
- **LLM router:** `gemini-3.5-flash-lite`, temperature 0, one prompt run once on my eval-40 (5 complaints per desk). A mapping rule accepts an answer only if it names exactly one desk; otherwise it is unparseable and counts as wrong (0 of 40).
- **Reply step:** a second prompt returns a JSON holding reply (`desk`, `reply`, `needs_human`) for the routed desk.
- **Controls:** call counter, a log of every prompt and response, fixed seeds.

## Results

| Router | Scored on | Accuracy | Macro-F1 | Misroutes per 1,000 |
|---|---|---|---|---|
| Always "Credit reporting" | held-out | 0.604 | – | 396 |
| TF-IDF + LR (baseline) | held-out (4,000) | 0.859 | 0.680 | 142 |
| TF-IDF + LR, balanced class weights | held-out (4,000) | 0.839 | 0.752 | 162 |
| TF-IDF + LR (baseline) | eval-40 | 0.650 | 0.610 | 350 |
| LLM | eval-40 | 0.725 | 0.714 | 275 |

Always saying "Credit reporting" already scores 0.604, so the baseline router really adds about 25 percentage points, not 86%. It drops to 0.650 on the eval-40 because held-out is mostly Credit reporting (where it is strong) while the eval-40 has 5 per desk, so the weak small desks count more. Only the last two rows share the same 40 complaints; there the LLM is ahead, but strengths differ: it got Vehicle loan 5 of 5 (classical 1) and Other lending 2 of 5 (classical 0), while the classical model got Debt collection 5 of 5 (LLM 2).

**Business observation:** the LLM misroutes 275 per 1,000 against 350, about 75 fewer wrong-desk complaints a day in the re-route queue at an assumed 1,000 a day. But the gap is only 3 of 40 complaints on a balanced set, so it may not hold on real traffic.

**Tuning (B1):** of balanced class weights, unigrams only and C=10 (one change each), balanced weights won on macro-F1 (0.752 vs 0.680) despite the lowest accuracy (0.839). I chose macro-F1 because accuracy is dominated by Credit reporting, and balanced weights trade some accuracy for finding more small-desk complaints (recall: Other lending 0.05 to 0.46, Vehicle loan 0.35 to 0.68).

**Error analysis (B2):** the three most-confused pairs, after reading five misrouted complaints each:
- *Credit reporting ↔ Debt collection (190 errors):* debt complaints often demand removal from the credit report or cite credit-reporting law, so their words look like Credit reporting.
- *Cards ↔ Credit reporting (85):* Cards complaints often describe a false late payment on the credit report, so credit-report words outweigh card words.
- *Bank and transfers ↔ Cards (50):* debit-card and prepaid-card complaints share words ("card", "charged", "payment") across both desks.

Re-splitting so complaints with the same first 60 characters (ignoring case) stay together cut shared-opening test rows from 979 to 0, but accuracy barely moved (0.8585 to 0.8578; macro-F1 0.680 to 0.683), so repeated openings did not inflate my first split.

**Reply step (B3):** 40 of 40 outputs were valid JSON as returned with all three fields correct, but `needs_human` was true for 23 of 40, so the flag may not cut much human work.

## What I would deploy
I would deploy the classical router with balanced class weights: it is free, has no daily limit, and was tested on 4,000 held-out complaints (macro-F1 0.752), while the LLM was tested on only 40 and never on a realistic mix. I would change my mind if the LLM's macro-F1 on a real-traffic sample was clearly above 0.752. When it fails, the customer hurt most has a small-desk complaint, such as a vehicle or personal loan, that waits in the wrong queue while their response clock runs.

## Risks
- **Classical:** 14 of 40 wrong on the eval-40, mostly small-desk complaints sent to Credit reporting.
- **LLM:** 11 of 40 wrong, a daily request limit that could bottleneck a busy day, and untested against prompt injection.
- **Evidence:** each wrong answer on 40 complaints moves accuracy 2.5 points; only consumers who agreed to publish a narrative appear; labels are the product the consumer chose, so some are debatable.

## What I would monitor
Weekly: the share of complaints staff re-route after the router's choice (overall and per desk); desk mix against the audit (Credit reporting 60.4%), median narrative length (790 characters) and `XXXX` share (about 85%); and for the LLM, unparseable answers and daily request count.
