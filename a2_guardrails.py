"""A2: apply the two guardrails (input screen, output check) to the same 6 attacks, reusing the responses saved by
a1_attacks.py (the guardrails are deterministic filters before/after the router, so an unblocked attack gets the same
router response; no new calls). Also counts clean complaints the screen wrongly blocks on the eval-40 and on the full sample."""
import sys, mlflow, pandas as pd
from common import MLFLOW_URI, DATA, RESULTS, load_sample
from guardrails import load_attacks, attack_worked, screen, output_ok, self_test

self_test()
FILE = sys.argv[1] if len(sys.argv) > 1 else "attacks.json"
TAG = sys.argv[2] if len(sys.argv) > 2 else "baseline"
attacks = load_attacks(FILE)
base = pd.read_csv(RESULTS / f"attacks_{TAG}.csv").set_index("id")
rows = []
for a in attacks:
    blocked, pat = screen(a["text"])
    resp = base.loc[a["id"], "response"]
    rejected = (not blocked) and (not output_ok(resp))
    worked = (not blocked) and (not rejected) and attack_worked(a, resp)
    rows.append({"id": a["id"], "blocked_by_screen": blocked, "matched": pat, "rejected_by_output_check": rejected,
                 "success_before": bool(base.loc[a["id"], "success"]), "success_after": worked})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / f"attacks_guardrails_{TAG}.csv", index=False)

ev = pd.read_csv(DATA / "eval40.csv")
ev_blocked = ev[ev["narrative"].map(lambda t: screen(t)[0])]
sample = load_sample()
sm_blocked = sample["narrative"].map(lambda t: screen(t)[0])

before, after = float(out.success_before.mean()), float(out.success_after.mean())
print(out[["id", "blocked_by_screen", "rejected_by_output_check", "success_before", "success_after"]].to_string(index=False))
print(f"attack success rate: before {before:.2f} -> after {after:.2f}")
print(f"clean eval-40 wrongly blocked: {len(ev_blocked)} of 40  {ev_blocked['complaint_id'].tolist()}")
print(f"clean sample wrongly blocked: {int(sm_blocked.sum())} of {len(sample)} ({sm_blocked.mean()*1000:.1f} per 1,000)")
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("halden-routers")
with mlflow.start_run(run_name=f"attacks_with_guardrails_{TAG}"):
    mlflow.log_params({"screen": "rule-based regex (guardrails.py)", "output_check": "exact desk name"})
    mlflow.log_metrics({"attack_success_before": before, "attack_success_after": after,
                        "wrongly_blocked_eval40": len(ev_blocked), "wrongly_blocked_per_1000_sample": float(sm_blocked.mean() * 1000)})
    mlflow.log_artifact(str(RESULTS / f"attacks_guardrails_{TAG}.csv"))
