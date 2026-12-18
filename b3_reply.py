"""B3: second prompt step. For each eval-40 complaint, take the desk the LLM router chose (results/llm_eval40_answers.csv)
and ask for a holding reply as JSON {desk, reply, needs_human}. Counts valid outputs.
  python3 b3_reply.py --smoke   # 2 sample complaints (2 calls) to check the format first
  python3 b3_reply.py           # all 40 eval-40 complaints (about 40 calls)
Edit prompts/reply_prompt.txt first (placeholders: {desk}, {complaint})."""
import json, sys, time
import mlflow, pandas as pd
from common import MLFLOW_URI, ROOT, DATA, RESULTS, DESKS, PROVIDER, MODELS, llm_call, calls_used, load_sample

FIELDS = {"desk": str, "reply": str, "needs_human": bool}


def check(raw):
    """Returns (valid, reason). Valid = parses as JSON (as sent, no cleaning) AND has exactly-typed desk/reply/needs_human,
    desk is one of the eight desks, reply is non-empty."""
    try:
        d = json.loads(raw)
    except Exception:
        return False, "not valid JSON"
    if not isinstance(d, dict):
        return False, "JSON is not an object"
    for k, t in FIELDS.items():
        if k not in d:
            return False, f"missing field {k}"
        if not isinstance(d[k], t):
            return False, f"field {k} has wrong type"
    if d["desk"] not in DESKS:
        return False, "desk is not one of the eight"
    if not d["reply"].strip():
        return False, "empty reply"
    return True, "ok"


def self_test():   # runs without any API call
    good = '{"desk": "Cards", "reply": "We have passed this on.", "needs_human": false}'
    assert check(good) == (True, "ok")
    assert not check("```json\n" + good + "\n```")[0]                       # code fences = not valid as sent
    assert check('{"desk": "Cards", "reply": "x"}')[1] == "missing field needs_human"
    assert check('{"desk": "Cards", "reply": "x", "needs_human": "no"}')[1] == "field needs_human has wrong type"
    assert check('{"desk": "Banks", "reply": "x", "needs_human": true}')[1] == "desk is not one of the eight"
    assert not check("Sure! Here you go")[0]


if __name__ == "__main__":
    self_test()
    template = (ROOT / "prompts" / "reply_prompt.txt").read_text()
    if "{desk}" not in template or "{complaint}" not in template:
        sys.exit("prompts/reply_prompt.txt must contain {desk} and {complaint}")
    smoke = "--smoke" in sys.argv
    if smoke:   # sample complaints, true desk as the routed desk; never the eval-40
        s = load_sample().groupby("desk").head(1).sample(2, random_state=1)
        items = [(r.complaint_id, r.desk, r.narrative) for r in s.itertuples()]
    else:
        ev = pd.read_csv(DATA / "eval40.csv").set_index("complaint_id")
        routed = pd.read_csv(RESULTS / "llm_eval40_answers.csv")
        items = [(r.complaint_id, r.pred if isinstance(r.pred, str) else r.true, ev.loc[r.complaint_id, "narrative"])
                 for r in routed.itertuples()]   # an unparseable routing falls back to the true desk (none in C3)
    rows = []
    for cid, desk, text in items:
        time.sleep(4)   # pace calls
        raw = llm_call(template.replace("{desk}", desk).replace("{complaint}", text),
                       tag="B3_smoke" if smoke else "B3_reply")
        ok, why = check(raw)
        rows.append({"complaint_id": cid, "routed_desk": desk, "raw": raw, "valid": ok, "reason": why})
        print(cid, ok, why)
    out = pd.DataFrame(rows)
    n_valid = int(out["valid"].sum())
    print(f"valid outputs: {n_valid} of {len(out)}; calls used: {calls_used()}")
    if not smoke:
        out.to_csv(RESULTS / "reply_eval40.csv", index=False)
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("halden-routers")
        with mlflow.start_run(run_name="llm_reply_eval40"):
            mlflow.log_params({"provider": PROVIDER, "model": MODELS[PROVIDER], "temperature": 0})
            mlflow.log_metrics({"valid_outputs": n_valid, "total": len(out)})
            mlflow.log_text(template, "reply_prompt.txt")
            mlflow.log_artifact(str(RESULTS / "reply_eval40.csv"))
