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
Every LLM call is counted (`logs/call_count.json`) and logged with prompt and raw response (`logs/llm_calls.jsonl`).
Learner key for eval-40: arnav.ganguly.apps@gmail.com
