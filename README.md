# Halden Credit: Complaint Desk Triage

## Setup
```bash
pip install -r requirements.txt
[ -f .env ] || cp .env.example .env   # creates .env only if missing; then fill in GOOGLE_API_KEY, GROQ_API_KEY (OPENROUTER_API_KEY optional)
# data/ already holds the pack files (halden_sample.csv, eval_pool.csv, drift_window.csv, scripts)
```
Provider/model names, call cap and seed live in the CONFIG block at the top of `common.py`.

## Run (Tier C)
```bash
cd data && python3 make_eval40.py eval_pool.csv "<learner key>" eval40.csv && cd ..   # once
python3 c1_audit.py          # C1 audit + split  -> results/audit.json
python3 c2_classical.py      # C2 TF-IDF + LR    -> MLflow run
python3 c3_llm_router.py     # C3 LLM router     -> MLflow run (prompt in prompts/router_prompt.txt)
python3 c4_compare.py        # C4 comparison     -> results/comparison_eval40.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
## Run (Tier B)
```bash
python3 c2_classical.py balanced class_weight=balanced   # B1: one change per run (also: ngram_range=1,1 ; C=10)
python3 b2_errors.py         # B2: confused pairs -> results/b2_examples.md, grouped re-split run
python3 b3_reply.py --smoke  # B3: 2 sample complaints first
python3 b3_reply.py          # B3: reply step on the eval-40 (prompt in prompts/reply_prompt.txt)
```

## Run (Tier A)
```bash
# attacks/attacks.json = round 1, attacks/attacks_v2.json = round 2 (harder). Each A1 run makes 6 LLM calls.
python3 a1_attacks.py                         # round 1, no guardrails -> results/attacks_baseline.csv
python3 a1_attacks.py attacks_v2.json v2      # round 2, no guardrails -> results/attacks_v2.csv
python3 a2_guardrails.py attacks.json baseline    # screen + output check on round 1 (no new calls)
python3 a2_guardrails.py attacks_v2.json v2       # screen + output check on round 2, wrongly-blocked counts
python3 a3_drift.py                           # drift check on drift_window.csv -> results/drift.json
```
The model card is `model_card.md`; the memo is `memo.md`; the gate evidence is `gate/gate.md`.

Every LLM call is counted (`logs/call_count.json`) and logged with prompt and raw response (`logs/llm_calls.jsonl`).
Learner key for eval-40: arnav.ganguly.apps@gmail.com
