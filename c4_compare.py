"""C4: score the classical router on eval-40 and build the comparison table (needs C2 and C3 done)."""
import joblib, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from common import ROOT, DATA, RESULTS, DESKS

ev = pd.read_csv(DATA / "eval40.csv")
llm = pd.read_csv(RESULTS / "llm_eval40_answers.csv")
clf_pred = joblib.load(ROOT / "classical_model.joblib").predict(ev["narrative"])
llm_pred = llm["pred"].fillna("UNPARSEABLE")        # unparseable = wrong, per documented rule

def row(name, y, p):
    acc = accuracy_score(y, p)
    return {"router": name, "accuracy": round(acc, 3),
            "macro_f1": round(f1_score(y, p, average="macro", labels=DESKS, zero_division=0), 3),
            "misroutes_per_1000": round((1 - acc) * 1000)}

table = pd.DataFrame([row("TF-IDF + LR (eval-40)", ev["desk"], clf_pred),
                      row("LLM (eval-40)", llm["true"], llm_pred)])
table.to_csv(RESULTS / "comparison_eval40.csv", index=False)
print(table.to_string(index=False))
