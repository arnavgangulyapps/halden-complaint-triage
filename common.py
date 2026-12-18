"""Shared config, data loading, split and the call-counted LLM wrapper."""
import json, os, time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

# ---- CONFIG: the only place to change provider / model (free-tier names change) ----
PROVIDER = "gemini"                     # "gemini" | "groq" | "openrouter"
MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
}
CALL_CAP = 100       # Tier B hard cap (C was 50, A is 150)
SEED = 42
MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"   # file store is deprecated in MLflow 3.x
LEARNER_KEY = "arnav.ganguly.apps@gmail.com"   # used with make_eval40.py; keep exactly the same
# ------------------------------------------------------------------------------------

DESKS = ["Credit reporting", "Debt collection", "Cards", "Bank and transfers",
         "Mortgage", "Student loan", "Vehicle loan", "Other lending"]
DATA = ROOT / "data"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
for d in (LOGS, RESULTS):
    d.mkdir(exist_ok=True)


def load_sample():
    return pd.read_csv(DATA / "halden_sample.csv")


def get_split(df):
    """80/20 split, stratified by desk, fixed seed. Returns (train, test)."""
    return train_test_split(df, test_size=0.2, stratify=df["desk"], random_state=SEED)


# ---------- LLM wrapper: counts every call (incl. retries), logs prompt + raw response ----------
_COUNT_FILE = LOGS / "call_count.json"


def calls_used():
    return json.loads(_COUNT_FILE.read_text()) if _COUNT_FILE.exists() else {}


def _bump(provider):
    c = calls_used()
    if sum(c.values()) >= CALL_CAP:
        raise RuntimeError(f"Call cap {CALL_CAP} reached ({c}). Stop, or raise CALL_CAP deliberately.")
    c[provider] = c.get(provider, 0) + 1
    _COUNT_FILE.write_text(json.dumps(c))


def llm_call(prompt, system=None, tag="", provider=None, retries=1):
    """One LLM call at temperature 0. Every attempt counts against the cap and is logged."""
    provider = provider or PROVIDER
    model = MODELS[provider]
    last = None
    for attempt in range(retries + 1):
        _bump(provider)
        try:
            text = _raw_call(provider, model, prompt, system)
            err = None
        except Exception as e:  # logged, then retried (retry is counted)
            text, err = None, repr(e)
            last = e
        with open(LOGS / "llm_calls.jsonl", "a") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(), "tag": tag, "provider": provider,
                                "model": model, "system": system, "prompt": prompt,
                                "response": text, "error": err}) + "\n")
        if err is None:
            return text
        time.sleep(5)   # pace after an error; on a rate limit, switch PROVIDER instead of hammering
    raise last


def _raw_call(provider, model, prompt, system):
    if provider == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        r = client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=0, system_instruction=system))
        return r.text
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    if provider == "groq":
        from groq import Groq
        r = Groq(api_key=os.environ["GROQ_API_KEY"]).chat.completions.create(
            model=model, messages=msgs, temperature=0)
        return r.choices[0].message.content
    if provider == "openrouter":
        import requests
        r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                          headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                          json={"model": model, "messages": msgs, "temperature": 0}, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    raise ValueError(provider)


def map_to_desk(answer):
    """Documented mapping rule: case-insensitive; if the answer contains exactly one of the
    eight desk names, that is the desk; zero or several distinct names -> None (unparseable)."""
    if not answer:
        return None
    found = {d for d in DESKS if d.lower() in answer.lower()}
    return found.pop() if len(found) == 1 else None


# ---------- classical model (shared by C2, B1, B2) ----------
BASE_PARAMS = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True, C=1.0, class_weight=None, max_iter=1000)


def make_model(params):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(
        TfidfVectorizer(ngram_range=params["ngram_range"], min_df=params["min_df"], sublinear_tf=params["sublinear_tf"]),
        LogisticRegression(C=params["C"], class_weight=params["class_weight"], max_iter=params["max_iter"]))
