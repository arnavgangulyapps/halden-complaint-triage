"""C3: run YOUR prompt once over eval40.csv, map answers to desks, log to MLflow.
Write your prompt in prompts/router_prompt.txt (use {complaint} where the narrative goes).
Test the prompt on 2-3 complaints from halden_sample.csv first, not on the eval-40."""
import sys, time
import mlflow, pandas as pd
from common import MLFLOW_URI, ROOT, DESKS, DATA, RESULTS, PROVIDER, MODELS, llm_call, map_to_desk, calls_used

prompt_path = ROOT / "prompts" / "router_prompt.txt"
template = prompt_path.read_text()
if "TODO" in template or "{complaint}" not in template:
    sys.exit("Write your prompt in prompts/router_prompt.txt first (must contain {complaint}).")

ev = pd.read_csv(DATA / "eval40.csv")
rows = []
for r in ev.itertuples():
    time.sleep(4)   # pace calls (~15/min) to stay under free-tier rate limits
    raw = llm_call(template.replace("{complaint}", r.narrative), tag="C3_eval40")
    rows.append({"complaint_id": r.complaint_id, "true": r.desk, "raw": raw, "pred": map_to_desk(raw)})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "llm_eval40_answers.csv", index=False)

# unparseable answers count as wrong (stated rule), and are reported separately
accuracy = float((out["pred"] == out["true"]).mean())
unparseable = int(out["pred"].isna().sum())

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("halden-routers")
with mlflow.start_run(run_name="llm_router_eval40"):
    mlflow.log_params({"provider": PROVIDER, "model": MODELS[PROVIDER], "temperature": 0})
    mlflow.log_metrics({"accuracy": accuracy, "unparseable": unparseable})
    mlflow.log_text(template, "prompt.txt")
    mlflow.log_artifact(str(RESULTS / "llm_eval40_answers.csv"))
print(f"accuracy={accuracy:.3f} unparseable={unparseable} calls_used={calls_used()}")
