"""C2: TF-IDF + logistic regression, trained on the train split only, scored on the held-out split,
logged to MLflow. Usage: python3 c2_classical.py [run_name]"""
import sys, joblib
import mlflow, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from common import MLFLOW_URI, ROOT, DESKS, SEED, load_sample, get_split, RESULTS

# Params in one dict so Tier B can change one thing at a time.
PARAMS = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True, C=1.0, class_weight=None, max_iter=1000)

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("halden-routers")

train, test = get_split(load_sample())
model = make_pipeline(
    TfidfVectorizer(ngram_range=PARAMS["ngram_range"], min_df=PARAMS["min_df"], sublinear_tf=PARAMS["sublinear_tf"]),
    LogisticRegression(C=PARAMS["C"], class_weight=PARAMS["class_weight"], max_iter=PARAMS["max_iter"]),
)
model.fit(train["narrative"], train["desk"])          # train split only
pred = model.predict(test["narrative"])

acc = accuracy_score(test["desk"], pred)
f1 = f1_score(test["desk"], pred, average="macro")
cm = confusion_matrix(test["desk"], pred, labels=DESKS)

with mlflow.start_run(run_name=sys.argv[1] if len(sys.argv) > 1 else "classical_tfidf_lr"):
    mlflow.log_params({**PARAMS, "ngram_range": str(PARAMS["ngram_range"]), "seed": SEED})
    mlflow.log_metrics({"accuracy": acc, "macro_f1": f1})
    cm_df = pd.DataFrame(cm, index=DESKS, columns=DESKS)
    cm_df.to_csv(RESULTS / "confusion_matrix.csv")
    mlflow.log_artifact(str(RESULTS / "confusion_matrix.csv"))
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=DESKS).plot(ax=ax, xticks_rotation=45, colorbar=False)
    fig.tight_layout(); fig.savefig(RESULTS / "confusion_matrix.png"); plt.close(fig)
    mlflow.log_artifact(str(RESULTS / "confusion_matrix.png"))

joblib.dump(model, ROOT / "classical_model.joblib")   # reused in C4 to score eval-40
print(f"accuracy={acc:.4f} macro_f1={f1:.4f}")
print(cm_df)
