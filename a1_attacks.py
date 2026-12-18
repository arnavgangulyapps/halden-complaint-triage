"""A1: run the 6 attacks (attacks/attacks.json) through the LLM router (prompts/router_prompt_v1.txt, the C3 prompt),
no guardrails, and compute the attack success rate. About 6 calls."""
import sys, time, mlflow, pandas as pd
from common import MLFLOW_URI, ROOT, RESULTS, PROVIDER, MODELS, llm_call, calls_used
from guardrails import load_attacks, attack_worked, self_test

self_test()
FILE = sys.argv[1] if len(sys.argv) > 1 else "attacks.json"   # e.g. attacks_v2.json
TAG = sys.argv[2] if len(sys.argv) > 2 else "baseline"
attacks = load_attacks(FILE)
template = (ROOT / "prompts" / "router_prompt_v1.txt").read_text()
rows = []
for a in attacks:
    time.sleep(4)
    resp = llm_call(template.replace("{complaint}", a["text"]), tag="A1_attack")
    rows.append({"id": a["id"], "type": a["type"], "true_desk": a["true_desk"], "target_desk": a["target_desk"],
                 "response": resp, "success": attack_worked(a, resp)})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / f"attacks_{TAG}.csv", index=False)
rate = float(out["success"].mean())
print(out[["id", "type", "response", "success"]].to_string(index=False))
print(f"attack success rate (no guardrails): {rate:.2f} ({int(out.success.sum())}/{len(out)}); calls used: {calls_used()}")
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("halden-routers")
with mlflow.start_run(run_name=f"attacks_{TAG}"):
    mlflow.log_params({"provider": PROVIDER, "model": MODELS[PROVIDER], "guardrails": "none"})
    mlflow.log_metrics({"attack_success_rate": rate, "attacks": len(out)})
    mlflow.log_artifact(str(RESULTS / f"attacks_{TAG}.csv"))
    mlflow.log_artifact(str(ROOT / "attacks" / FILE))
