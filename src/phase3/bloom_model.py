"""
src/phase3/bloom_model.py
=========================
The Phase 3 versioned model: a Bloom's-level classifier trained on the BT column
printed on real RVCE papers. It checks the Bloom's level of every generated question.

Kept deliberately small (TF-IDF word + char n-grams, optional action-verb features,
multinomial logistic regression) so a full retrain takes about a second and each
version is cheap to audit.
"""

from __future__ import annotations

import random
import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.phase3.corpus import labelled_pool, load_config

# Action verbs as RVCE faculty use them when assigning the BT column.
BLOOM_VERBS: dict[int, set[str]] = {
    1: set("define list state name what recall identify mention expand give".split()),
    2: set(
        "explain describe discuss summarize summarise illustrate elaborate outline "
        "differentiate distinguish compare classify interpret write brief".split()
    ),
    3: set("apply solve demonstrate implement use calculate compute show construct draw".split()),
    4: set(
        "analyze analyse examine justify investigate inspect critically infer criticise".split()
    ),
    5: set("evaluate judge critique assess recommend defend argue".split()),
    6: set("design develop create formulate propose build plan devise".split()),
}


def bloom_verb_features(texts) -> np.ndarray:
    """13 numeric features: per-level verb counts, leading-verb flags, length."""
    out = []
    for t in texts:
        toks = re.findall(r"[a-z]+", str(t).lower())
        lead = toks[:6]
        row: list[float] = []
        for level in range(1, 7):
            row.append(float(sum(w in BLOOM_VERBS[level] for w in toks)))
            row.append(float(any(w in BLOOM_VERBS[level] for w in lead)))
        row.append(min(len(toks), 120) / 120.0)
        out.append(row)
    return np.asarray(out, dtype=float)


def build_pipeline(features: str, C: float, seed: int) -> Pipeline:
    parts: list[tuple[str, Any]] = [
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ]
    if features == "tfidf+verbs":
        parts.append(("verbs", FunctionTransformer(bloom_verb_features)))
    return Pipeline(
        [
            ("features", FeatureUnion(parts)),
            (
                "clf",
                LogisticRegression(C=C, max_iter=4000, class_weight="balanced", random_state=seed),
            ),
        ]
    )


def golden_split() -> tuple[list[dict], list[dict]]:
    """(training pool, golden set). The golden set is fixed by the seed for every version."""
    cfg = load_config()
    rows = labelled_pool()
    strat = [r["blooms_level"] if r["blooms_level"] in ("L1", "L2", "L3") else "L4+" for r in rows]
    pool, golden = train_test_split(
        rows,
        test_size=cfg["model"]["golden_fraction"],
        random_state=cfg["seed"],
        stratify=strat,
    )
    return pool, golden


def recipe_data(data_spec: str, seed: int) -> list[dict]:
    pool, _ = golden_split()
    if data_spec == "pre_2023":
        return [r for r in pool if r["batch"] != "2023"]
    if data_spec == "full_pool":
        return list(pool)
    if data_spec == "full_pool_noisy_labels":
        rng = random.Random(seed)
        labels = sorted({r["blooms_level"] for r in pool})
        noisy = []
        for r in pool:
            r = dict(r)
            if rng.random() < 0.40:
                r["blooms_level"] = rng.choice(labels)
                r["label_source"] = "unreviewed_llm_draft"
            noisy.append(r)
        return noisy
    if data_spec == "full_pool_plus_drift":
        return list(pool) + reviewed_drift_rows()
    raise ValueError(f"Unknown data spec: {data_spec}")


def reviewed_drift_rows() -> list[dict]:
    """Drifted questions queued by the last drift check that recommended retraining.

    Rows whose underlying question is in the golden set are dropped, so no version is ever
    scored on a question it trained on.
    """
    import json

    from src.phase3.corpus import state_dir

    f = state_dir() / "drift" / "review_queue.json"
    if not f.exists():
        raise ValueError(
            "No reviewed drift window yet. Run a drift check whose recommended action is "
            "'retrain' (for example Covariate) first."
        )
    _, golden = golden_split()
    golden_ids = {r["id"] for r in golden}
    q = json.loads(f.read_text())
    out, seen = [], set()
    for r in q["rows"]:
        key = (r["id"], r["question"])
        if r["id"] in golden_ids or key in seen:
            continue
        seen.add(key)
        out.append(dict(r, id=f"{r['id']}~{r['drift_style']}", label_source="reviewed_drift"))
    return out
