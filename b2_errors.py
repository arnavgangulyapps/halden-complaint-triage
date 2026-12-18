"""B2: (1) the 3 most-confused desk pairs + 5 misrouted examples each -> results/b2_examples.md
      (2) re-split so complaints with the same first 60 characters stay on the same side, rerun, log to MLflow.
Grouping key: first 60 characters, lower-cased and stripped (so capitalisation-only variants group together)."""
import joblib, mlflow, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from common import MLFLOW_URI, ROOT, DESKS, SEED, BASE_PARAMS, make_model, load_sample, get_split, RESULTS

df = load_sample()
key = lambda d: d["narrative"].str[:60].str.lower().str.strip()
train, test = get_split(df)

# ---- (1) confused pairs on the baseline stratified split ----
model = joblib.load(ROOT / "classical_model.joblib")
test = test.assign(pred=model.predict(test["narrative"]))
wrong = test[test.pred != test.desk]
pairs = (wrong.assign(pair=wrong.apply(lambda r: " <-> ".join(sorted([r.desk, r.pred])), axis=1))
              .groupby("pair").size().sort_values(ascending=False))
print("Most-confused desk pairs (errors in both directions):\n", pairs.head(6).to_string(), "\n")
out = ["# B2: top 3 confused desk pairs, 5 misrouted complaints each (read these yourself)\n"]
for pair, n in pairs.head(3).items():
    a, b = pair.split(" <-> ")
    rows = wrong[((wrong.desk == a) & (wrong.pred == b)) | ((wrong.desk == b) & (wrong.pred == a))]
    out.append(f"\n## {pair}  ({n} errors)\n")
    for r in rows.sample(min(5, len(rows)), random_state=SEED).itertuples():
        out.append(f"- id {r.complaint_id} | true: **{r.desk}** | predicted: **{r.pred}**\n  > {r.narrative[:600].replace(chr(10), ' ')}\n")
(RESULTS / "b2_examples.md").write_text("".join(out))

# ---- (2) leakage count + grouped re-split ----
leak_strat = int(key(test).isin(set(key(train))).sum())
print(f"Stratified split: {leak_strat} of {len(test)} test complaints share a first-60 opening with a training complaint")

groups = key(df)
tr_i, te_i = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, df["desk"], groups))
gtrain, gtest = df.iloc[tr_i], df.iloc[te_i]
leak_group = int(key(gtest).isin(set(key(gtrain))).sum())
m = make_model(BASE_PARAMS).fit(gtrain["narrative"], gtrain["desk"])
p = m.predict(gtest["narrative"])
acc, f1 = accuracy_score(gtest["desk"], p), f1_score(gtest["desk"], p, average="macro")

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("halden-routers")
with mlflow.start_run(run_name="classical_grouped_split"):
    mlflow.log_params({**BASE_PARAMS, "ngram_range": str(BASE_PARAMS["ngram_range"]), "seed": SEED,
                       "split": "StratifiedGroupKFold(5) fold 1, group=first 60 chars lower-cased"})
    mlflow.log_metrics({"accuracy": acc, "macro_f1": f1, "test_rows": len(gtest),
                        "test_rows_sharing_opening_with_train": leak_group})
    mlflow.log_artifact(str(RESULTS / "b2_examples.md"))
print(f"Grouped split: train={len(gtrain)} test={len(gtest)} shared-opening test rows={leak_group}")
print(f"Grouped split: accuracy={acc:.4f} macro_f1={f1:.4f}")
