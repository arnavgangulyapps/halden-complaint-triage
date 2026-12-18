"""C1: audit halden_sample.csv and show the 80/20 split. Writes results/audit.json."""
import json
from common import load_sample, get_split, RESULTS, SEED

df = load_sample()
shares = df["desk"].value_counts(normalize=True)
n = df["narrative"].str.len()
first60 = df["narrative"].str[:60]
first60_ci = first60.str.lower()

audit = {
    "rows": len(df),
    "desk_share": shares.round(4).to_dict(),
    "majority_desk": shares.index[0],
    "majority_accuracy": round(float(shares.iloc[0]), 4),
    "narrative_len_median": float(n.median()),
    "narrative_len_p99": float(n.quantile(0.99)),
    "share_with_XXXX": round(float(df["narrative"].str.contains("XXXX", regex=False).mean()), 4),
    # rows whose first 60 chars appear on at least one other row
    "rows_sharing_first60": int(first60.duplicated(keep=False).sum()),
    "rows_sharing_first60_ignoring_case": int(first60_ci.duplicated(keep=False).sum()),
}
train, test = get_split(df)
audit["split"] = {"seed": SEED, "train": len(train), "test": len(test),
                  "test_desk_share": test["desk"].value_counts(normalize=True).round(4).to_dict()}

(RESULTS / "audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
