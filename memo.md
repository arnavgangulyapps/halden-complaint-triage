# Halden Credit: Complaint Desk Triage

## Situation
Halden Credit is a fictional mid-size lender whose coordinators read each free-text complaint and send it to one of eight desks. A complaint sent to the wrong desk waits in a queue until someone re-routes it, and the customer's response clock keeps running. The complaints are real and messy. I set out to answer three questions: can a router pick the right desk? Is a classical model or a prompted LLM better? What happens when a complaint contains an attack, such as a prompt injection?

## What I built
1. **Data split:** 80/20 (16,000 train, 4,000 held out), stratified by desk because the data is imbalanced, with a fixed seed (42).
2. **Classical router:** TF-IDF turns each complaint into word and phrase scores that favour distinctive words, and logistic regression learns which patterns point to which desk. It was trained on the training split only, scored on the held-out split, and logged in MLflow.
3. **LLM router:** `gemini-3.5-flash-lite` with a classification prompt, run once on my eval-40 (5 complaints per desk) at temperature 0. A mapping rule turns each answer into a desk: exactly one desk name means that desk; none or several means unparseable, which counts as wrong. 0 of 40 were unparseable.
4. **Controls:** a call counter capped at 50, a log of every prompt and response, and fixed seeds so the repo can be re-run.

## Results

| Router | Scored on | Accuracy | Macro-F1 | Misroutes per 1,000 |
|---|---|---|---|---|
| Always "Credit reporting" | held-out | 0.604 | – | 396 |
| TF-IDF + LR | held-out (4,000) | 0.859 | 0.680 | 141 |
| TF-IDF + LR | eval-40 | 0.650 | 0.610 | 350 |
| LLM | eval-40 | 0.725 | 0.714 | 275 |

An accuracy of 0.859 sounds great, but a rule that always says "Credit reporting" already scores 0.604, so the router really adds about 25 percentage points. I also report macro-F1 so every desk counts equally instead of the one big desk dominating.

The classical model drops to 0.650 on the eval-40 because held-out mirrors real traffic (mostly Credit reporting, where it is strong), while the eval-40 has 5 complaints per desk, so the weak small desks count much more. Only the last two rows use the same 40 complaints, so that is the fair comparison. The LLM is ahead, but their strengths differ: the LLM got Vehicle loan 5 of 5 (classical 1) and Other lending 2 of 5 (classical 0), while the classical model got Debt collection 5 of 5 (LLM 2).

**Business observation:** the LLM misroutes 275 per 1,000 against 350 for the classical model. At an assumed 1,000 complaints a day, that is about 75 fewer wrong-desk complaints entering the re-route queue daily. However, the gap is only 3 complaints out of 40 and the eval-40 is balanced, so I cannot say it would hold on real traffic.

## What I would deploy
I would deploy the classical router: it costs nothing, has no daily limit, and was tested on 4,000 held-out complaints that mirror real traffic, while the LLM was only tested on 40 and never on a realistic mix. I would change my mind if the LLM's macro-F1 on a sample that mirrors real traffic was clearly above the classical model's 0.680, or if the small-desk misses (Other lending 5% recall, Vehicle loan 35% on held-out) proved too costly. When the classical router fails, the customer hurt most has a small-desk complaint, such as a vehicle or personal loan, that is sent to Credit reporting and waits in the re-route queue.

## Risks
- **Classical router:** got 14 of 40 wrong on the eval-40, mostly small-desk complaints sent to Credit reporting.
- **LLM router:** got 11 of 40 wrong (Credit reporting was the most common wrong answer), has a daily request limit that could bottleneck a busy day, and is untested against prompt injection.
- **Data and evidence:** 40 complaints means each wrong answer moves accuracy 2.5 points. Only customers who agreed to publish a narrative appear. 5,174 complaints share their first 60 characters with another, so a normal split may flatter the classical score.

## What I would monitor
1. **Re-route rate:** the share of complaints staff re-route after the router's choice, overall and per desk. It is the closest real-world measure of accuracy.
2. **Incoming complaints:** desk mix against my audit (Credit reporting 60.4%), median narrative length (790 characters) and `XXXX` share (about 85%). Changes here warn that performance will be affected.
3. **LLM only:** unparseable answers and the daily request count against the limit.
