"""C2 / B1: TF-IDF + logistic regression, trained on the train split only, scored on the held-out split,
logged to MLflow. Baseline: python3 c2_classical.py
B1 (change ONE thing per run): python3 c2_classical.py run_name key=value
  e.g.  python3 c2_classical.py balanced class_weight=balanced
        python3 c2_classical.py unigrams ngram_range=1,1
        python3 c2_classical.py C10 C=10"""
import sys, joblib
import mlflow, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from common import MLFLOW_URI, ROOT, DESKS, SEED, BASE_PARAMS, make_model, load_sample, get_split, RESULTS

name = sys.argv[1] if len(sys.argv) > 1 else "classical_tfidf_lr"
changes = dict(a.split("=", 1) for a in sys.argv[2:])
PARAMS = dict(BASE_PARAMS)
for k, v in changes.items():
    assert k in PARAMS, f"unknown param {k}"
    if k == "ngram_range": PARAMS[k] = tuple(int(x) for x in v.split(","))
    elif k == "class_weight": PARAMS[k] = None if v == "None" else v
    elif k == "min_df" or k == "max_iter": PARAMS[k] = int(v)
    elif k == "sublinear_tf": PARAMS[k] = v == "True"
    else: PARAMS[k] = float(v)
assert len(changes) <= 1, "B1 rule: change one thing at a time"

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("halden-routers")

train, test = get_split(load_sample())
model = make_model(PARAMS)
model.fit(train["narrative"], train["desk"])          # train split only
pred = model.predict(test["narrative"])

acc = accuracy_score(test["desk"], pred)
f1 = f1_score(test["desk"], pred, average="macro")
cm = confusion_matrix(test["desk"], pred, labels=DESKS)
cm_df = pd.DataFrame(cm, index=DESKS, columns=DESKS)
tag = "" if not changes else f"_{name}"

with mlflow.start_run(run_name=name):
    mlflow.log_params({**PARAMS, "ngram_range": str(PARAMS["ngram_range"]), "seed": SEED})
    mlflow.set_tag("changed_vs_baseline", ",".join(f"{k}={v}" for k, v in changes.items()) or "none (baseline)")
    mlflow.log_metrics({"accuracy": acc, "macro_f1": f1})
    cm_df.to_csv(RESULTS / f"confusion_matrix{tag}.csv")
    mlflow.log_artifact(str(RESULTS / f"confusion_matrix{tag}.csv"))
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=DESKS).plot(ax=ax, xticks_rotation=45, colorbar=False)
    fig.tight_layout(); fig.savefig(RESULTS / f"confusion_matrix{tag}.png"); plt.close(fig)
    mlflow.log_artifact(str(RESULTS / f"confusion_matrix{tag}.png"))

if not changes:   # only the baseline is saved for C4
    joblib.dump(model, ROOT / "classical_model.joblib")
print(f"{name}: accuracy={acc:.4f} macro_f1={f1:.4f}  changed={changes or 'baseline'}")
