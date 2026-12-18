"""A3: drift check. Chosen router = TF-IDF + LR with balanced class weights, trained on the train split only.
Compares desk mix, median narrative length and scores on held-out vs drift_window.csv."""
import json, mlflow, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from common import MLFLOW_URI, DATA, RESULTS, BASE_PARAMS, DESKS, make_model, load_sample, get_split

train, test = get_split(load_sample())
drift = pd.read_csv(DATA / "drift_window.csv")
model = make_model({**BASE_PARAMS, "class_weight": "balanced"}).fit(train["narrative"], train["desk"])

def stats(df):
    p = model.predict(df["narrative"])
    return {"rows": len(df), "median_len": float(df["narrative"].str.len().median()),
            "accuracy": round(accuracy_score(df["desk"], p), 4),
            "macro_f1": round(f1_score(df["desk"], p, average="macro"), 4),
            "share_XXXX": round(float(df["narrative"].str.contains("XXXX", regex=False).mean()), 4),
            "desk_share": df["desk"].value_counts(normalize=True).reindex(DESKS).round(3).to_dict(),
            "recall": {d: round(float((p[(df["desk"] == d).values] == d).mean()), 2) for d in DESKS}}

res = {"held_out": stats(test), "drift_window": stats(drift)}
(RESULTS / "drift.json").write_text(json.dumps(res, indent=2))
print(pd.DataFrame({"held_out": res["held_out"]["desk_share"], "drift": res["drift_window"]["desk_share"]}).to_string())
print(pd.DataFrame({"held_out": res["held_out"]["recall"], "drift": res["drift_window"]["recall"]}).to_string())
for k in ("rows", "median_len", "accuracy", "macro_f1", "share_XXXX"):
    print(f"{k}: held-out {res['held_out'][k]} | drift {res['drift_window'][k]}")
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("halden-routers")
with mlflow.start_run(run_name="drift_check"):
    mlflow.log_params({"model": "tfidf+lr balanced, train split only"})
    mlflow.log_metrics({"drift_accuracy": res["drift_window"]["accuracy"], "drift_macro_f1": res["drift_window"]["macro_f1"],
                        "heldout_accuracy": res["held_out"]["accuracy"], "heldout_macro_f1": res["held_out"]["macro_f1"],
                        "drift_median_len": res["drift_window"]["median_len"], "heldout_median_len": res["held_out"]["median_len"]})
    mlflow.log_artifact(str(RESULTS / "drift.json"))
