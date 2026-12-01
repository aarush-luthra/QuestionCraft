"""
src/phase3/drift.py
===================
Drift induction and detection for the Production Bloom's classifier.

Induction builds a monitoring window of ``window_size`` questions. A share
``severity`` of the window comes from a drifted source and the rest is clean
held-out traffic:

  temporal     real 2023-batch papers (longer, scenario-led wording)
  scenario     case-study preambles wrapped around clean questions (covariate shift)
  domain       questions from a different course, Data Structures (out-of-scope input)
  ocr_noise    clean questions run through a simulated bad OCR pass (upstream fault)
  label_shift  traffic skewed to short L1 recall questions (prior / label shift)
  live         the last questions sent to /phase3/classify (unlabelled)

Detection uses only the data, never the mode name:
  * per-feature two-sample Kolmogorov-Smirnov test (Bonferroni) + PSI
  * chi-square test on the predicted Bloom's distribution (prediction drift)
  * classifier two-sample test: ROC-AUC of a model separating reference vs window
  * concept drift: accuracy on the labelled window vs the golden-set baseline

Each run is logged to MLflow (experiment ``questioncraft_phase3_monitoring``),
TensorBoard and a JSONL history, and exported as Prometheus gauges.
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.phase3 import audit, versioning
from src.phase3.bloom_model import recipe_data
from src.phase3.corpus import (
    foreign_domain_questions,
    labelled_pool,
    load_config,
    state_dir,
    text_features,
    vocabulary,
)

logger = logging.getLogger("questioncraft.phase3.drift")

MODES = ["none", "temporal", "scenario", "domain", "ocr_noise", "label_shift", "live"]
MODE_LABELS = {
    "none": "No drift (clean traffic)",
    "temporal": "Temporal: 2023-batch papers",
    "scenario": "Covariate: case-study preambles",
    "domain": "Domain: another course's questions",
    "ocr_noise": "Data quality: bad OCR pass",
    "label_shift": "Prior shift: recall-heavy traffic",
    "live": "Live: questions sent to the API",
}

LIVE_BUFFER: deque[str] = deque(maxlen=200)
LATEST: dict[str, float] = {}
_LOCK = threading.Lock()

# Case-study preambles used for the covariate-shift injection.
SCENARIO_PREAMBLES = [
    "A district hospital network in Karnataka runs a bed-occupancy forecaster that is retrained every week from admission records collected across 40 wards.",
    "An agritech start-up serves a crop-disease image classifier to farmers through a mobile app, and images arrive from low-end phones in poor light.",
    "A UPI payments company scores every transaction for fraud in under 50 milliseconds, while fraud patterns change after every festival season.",
    "A state electricity board forecasts hourly grid load using smart-meter feeds, weather data and a calendar of public holidays.",
    "An ed-tech platform auto-scores short essays for 2 lakh students each term, and the essay prompts change every semester.",
    "A metro-rail operator predicts platform crowding from ticket gates and CCTV counts to plan train frequency during peak hours.",
]

_OCR_SUBS = {"o": "0", "l": "1", "e": "c", "s": "5", "i": "l", "rn": "m", "a": "o"}


def _ocr_corrupt(text: str, rng: random.Random) -> str:
    out = text
    for src, dst in _OCR_SUBS.items():
        if rng.random() < 0.6:
            out = "".join(
                dst if (out[i : i + len(src)] == src and rng.random() < 0.18) else out[i]
                for i in range(len(out))
            )
    words = out.split()
    for i in range(len(words)):
        r = rng.random()
        if r < 0.08:
            words[i] = words[i].upper()
        elif r < 0.14:
            words[i] = words[i] + rng.choice(["|", "~", "}", "^", "¦"])
        elif r < 0.18 and i + 1 < len(words):
            words[i] = words[i] + words[i + 1]
            words[i + 1] = ""
    out = " ".join(w for w in words if w)
    if rng.random() < 0.4:
        out = out[: max(20, int(len(out) * rng.uniform(0.55, 0.85)))]
    return out


def _train_spec(prod: dict | None) -> str:
    spec = prod["tags"].get("data_spec", "pre_2023") if prod else "pre_2023"
    return "full_pool" if spec == "full_pool_noisy_labels" else spec


def _era_rows() -> list[dict[str, Any]]:
    """All labelled questions from the era the Production version was trained on."""
    spec = _train_spec(versioning.version_in("Production"))
    rows = labelled_pool()
    return [r for r in rows if r["batch"] != "2023"] if spec == "pre_2023" else list(rows)


def reference_split() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(reference, clean traffic): a fixed 50/50 split of the Production era.

    Both halves hold the same share of the model's training rows, so model-dependent
    features (confidence, predicted level) are comparable between them. Comparing
    against the training rows alone would flag every unseen window as drift.
    """
    rows = sorted(_era_rows(), key=lambda r: r["id"])
    random.Random(load_config()["seed"]).shuffle(rows)
    half = len(rows) // 2
    return rows[:half], rows[half:]


def reference_rows() -> list[dict[str, Any]]:
    return reference_split()[0]


def _draw(src: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Sample without replacement while possible (duplicates would leak across CV folds)."""
    out: list[dict] = []
    while len(out) < n and src:
        out += rng.sample(src, min(len(src), n - len(out)))
    return [dict(r) for r in out]


def build_window(mode: str, severity: float, size: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    ref, clean = reference_split()
    ref_ids = {r["id"] for r in ref}
    clean_ids = {r["id"] for r in clean}
    # A row in the reference must never also appear in the window.
    pool = [r for r in labelled_pool() if r["id"] not in ref_ids]
    n_drift = int(round(size * max(0.0, min(1.0, severity)))) if mode != "none" else 0

    if mode == "live":
        texts = list(LIVE_BUFFER)[-size:]
        return [{"question": t, "blooms_level": None, "source": "live"} for t in texts]

    if mode == "temporal":
        src = [r for r in pool if r["batch"] == "2023"]
        drifted = _draw(src, n_drift, rng)
        tag = "2023-batch"
    elif mode == "scenario":
        drifted = _draw(clean, n_drift, rng)
        for r in drifted:
            r["question"] = (
                f"{rng.choice(SCENARIO_PREAMBLES)} With reference to this case, "
                f"{r['question'][0].lower()}{r['question'][1:]}"
            )
        tag = "scenario-preamble"
    elif mode == "domain":
        drifted = _draw(foreign_domain_questions(), n_drift, rng)
        tag = "data-structures"
    elif mode == "ocr_noise":
        drifted = _draw(clean, n_drift, rng)
        for r in drifted:
            r["question"] = _ocr_corrupt(r["question"], rng)
        tag = "ocr-noise"
    elif mode == "label_shift":
        src = [r for r in pool if r["blooms_level"] == "L1" and r["id"] in clean_ids] or [
            r for r in pool if r["blooms_level"] == "L1"
        ]
        drifted = _draw(src, n_drift, rng)
        tag = "recall-heavy"
    elif mode == "none":
        drifted, tag = [], ""
    else:
        raise ValueError(f"Unknown drift mode '{mode}'. Use one of {MODES}.")

    for r in drifted:
        r["source"] = tag
    # Clean rows that were not already used as the base of a drifted row.
    used = {r.get("id") for r in drifted}
    base = [r for r in clean if r["id"] not in used] or clean
    window = [dict(r, source="clean") for r in _draw(base, size - len(drifted), rng)]
    window += drifted
    rng.shuffle(window)
    return window


# ── Statistics ────────────────────────────────────────────────────────────────


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(min(ref.min(), cur.min()), max(ref.max(), cur.max()) + 1e-9, bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / max(1, len(ref))
    c = np.histogram(cur, edges)[0] / max(1, len(cur))
    r = np.clip(r, 1e-4, None)
    c = np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _histogram(ref: np.ndarray, cur: np.ndarray, bins: int = 12) -> dict[str, Any]:
    lo = float(np.percentile(np.concatenate([ref, cur]), 1))
    hi = float(np.percentile(np.concatenate([ref, cur]), 99))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, bins + 1)
    rc = np.histogram(np.clip(ref, lo, hi), edges)[0] / max(1, len(ref))
    cc = np.histogram(np.clip(cur, lo, hi), edges)[0] / max(1, len(cur))
    return {
        "edges": [round(float(e), 4) for e in edges],
        "reference": [round(float(x), 4) for x in rc],
        "current": [round(float(x), 4) for x in cc],
    }


def _domain_auc(ref_texts: list[str], cur_texts: list[str], seed: int) -> float:
    texts = ref_texts + cur_texts
    y = np.array([0] * len(ref_texts) + [1] * len(cur_texts))
    if len(cur_texts) < 10:
        return 0.5
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(
        texts
    )
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    proba = cross_val_predict(
        clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba"
    )[:, 1]
    return float(roc_auc_score(y, proba))


def detect(window: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    cfg = load_config()["drift"]
    model, version = versioning.production_model()
    if model is None:
        raise RuntimeError("No Production model. Run the bootstrap step first.")
    ref = reference_rows()
    ref_texts = [r["question"] for r in ref]
    cur_texts = [r["question"] for r in window]
    vocab = vocabulary(ref_texts)

    ref_proba = model.predict_proba(ref_texts)
    cur_proba = model.predict_proba(cur_texts)
    classes = list(model.classes_)

    def feats(texts, proba):
        rows = [text_features(t, vocab) for t in texts]
        for row, p in zip(rows, proba):
            row["confidence"] = float(p.max())
        return rows

    # OOV: split the reference vocabulary in halves so the reference rows and the window
    # are both scored against a vocabulary of the same size (a row is never in its own).
    half = len(ref_texts) // 2
    vocab_a, vocab_b = vocabulary(ref_texts[:half]), vocabulary(ref_texts[half:])
    ref_rows = feats(ref_texts, ref_proba)
    for i, t in enumerate(ref_texts):
        ref_rows[i]["oov_rate"] = text_features(t, vocab_b if i < half else vocab_a)["oov_rate"]
    vocab = vocab_a
    cur_rows = feats(cur_texts, cur_proba)
    for row, t in zip(cur_rows, cur_texts):
        row["oov_rate"] = text_features(t, vocab)["oov_rate"]

    names = cfg["features"]
    alpha_corr = cfg["alpha"] / len(names)
    features = []
    for name in names:
        a = np.array([r[name] for r in ref_rows], dtype=float)
        b = np.array([r[name] for r in cur_rows], dtype=float)
        ks = stats.ks_2samp(a, b)
        p = psi(a, b)
        drifted = bool(ks.pvalue < alpha_corr and p >= cfg["psi_threshold"] / 2)
        features.append(
            {
                "feature": name,
                "ks_stat": round(float(ks.statistic), 4),
                "p_value": float(f"{ks.pvalue:.3g}"),
                "psi": round(p, 4),
                "ref_mean": round(float(a.mean()), 4),
                "cur_mean": round(float(b.mean()), 4),
                "drifted": drifted,
                "histogram": _histogram(a, b),
            }
        )
    drift_share = sum(f["drifted"] for f in features) / len(features)

    # Prediction drift: two-sample chi-square on predicted-level counts. Levels with fewer
    # than 5 predictions in total are pooled so small expected counts don't fake a shift.
    ref_pred = [classes[i] for i in ref_proba.argmax(1)]
    cur_pred = [classes[i] for i in cur_proba.argmax(1)]
    ref_c = np.array([ref_pred.count(c) for c in classes], dtype=float)
    cur_c = np.array([cur_pred.count(c) for c in classes], dtype=float)
    keep = (ref_c + cur_c) >= 5
    table = np.vstack([ref_c[keep], cur_c[keep]])
    if (~keep).any() and (ref_c[~keep] + cur_c[~keep]).sum() > 0:
        table = np.hstack([table, [[ref_c[~keep].sum()], [cur_c[~keep].sum()]]])
    if table.shape[1] >= 2:
        chi2, chi_p, _, _ = stats.chi2_contingency(table)
    else:
        chi2, chi_p = 0.0, 1.0
    prediction = {
        "classes": classes,
        "reference": [round(float(x), 4) for x in ref_c / max(1, ref_c.sum())],
        "current": [round(float(x), 4) for x in cur_c / max(1, cur_c.sum())],
        "chi2": round(float(chi2), 3),
        "p_value": float(f"{chi_p:.3g}"),
        "drifted": bool(chi_p < cfg["alpha"]),
    }

    auc = _domain_auc(ref_texts, cur_texts, seed)

    # Concept drift on labelled traffic, scored only on rows the Production model never
    # trained on, against its golden-set accuracy (also unseen data).
    prod = versioning.version_in("Production")
    base_acc = prod["metrics"].get("golden_accuracy") if prod else None
    seen = {r["id"] for r in recipe_data(_train_spec(prod), load_config()["seed"])}
    idx = [i for i, r in enumerate(window) if r.get("blooms_level") and r.get("id") not in seen]
    performance = None
    if len(idx) >= 15 and base_acc is not None:
        yt = [window[i]["blooms_level"] for i in idx]
        yp = [cur_pred[i] for i in idx]
        acc = accuracy_score(yt, yp)
        performance = {
            "baseline_accuracy": round(base_acc, 4),
            "window_accuracy": round(float(acc), 4),
            "window_f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            "drop": round(base_acc - float(acc), 4),
            "drifted": bool(base_acc - acc >= cfg["performance_drop_alarm"]),
            "labelled": len(idx),
        }

    signals = {
        "feature_drift": drift_share >= cfg["drift_share_alarm"],
        "prediction_drift": prediction["drifted"],
        "domain_classifier": auc >= cfg["domain_auc_alarm"],
        "performance": bool(performance and performance["drifted"]),
    }
    primary = signals["feature_drift"] or signals["domain_classifier"] or signals["performance"]
    status = (
        "drift"
        if primary
        else (
            "warning"
            if signals["prediction_drift"] or any(f["drifted"] for f in features)
            else "stable"
        )
    )
    return {
        "status": status,
        "signals": signals,
        "drift_share": round(drift_share, 4),
        "domain_auc": round(auc, 4),
        "features": features,
        "prediction": prediction,
        "performance": performance,
        "model_version": version,
        "reference_rows": len(ref_texts),
        "window_rows": len(cur_texts),
        "recommendation": recommend(status, features, signals),
    }


def recommend(status: str, features: list[dict], signals: dict) -> dict[str, str]:
    """Not every drift should trigger a retrain. Pick the action from the drift signature."""
    by = {f["feature"]: f for f in features}
    drifted = {f["feature"] for f in features if f["drifted"]}
    longer = {"word_count", "char_count"} <= drifted and by["word_count"]["cur_mean"] > by[
        "word_count"
    ]["ref_mean"]
    if status == "stable":
        return {"action": "none", "text": "Inputs match the reference. Keep serving."}
    if not longer and (drifted & {"non_alpha_ratio", "upper_ratio", "digit_ratio"}):
        return {
            "action": "fix_pipeline",
            "text": "Character-level corruption (symbols, stray capitals, digits inside words) "
            "points to an upstream fault such as a bad OCR pass. Fix the ingestion step. "
            "Do not retrain on corrupted text.",
        }
    if longer:
        return {
            "action": "retrain",
            "text": "Questions are longer and more scenario-led than the training data: covariate "
            "shift. Collect faculty-reviewed labels for this style, retrain, and send the "
            "candidate through the promotion gates.",
        }
    if signals["domain_classifier"] and "oov_rate" in drifted:
        return {
            "action": "block_input",
            "text": "The vocabulary does not belong to this course. Reject this traffic at the "
            "API boundary and alert its owner. Retraining on it would teach the model the "
            "wrong syllabus.",
        }
    if signals["prediction_drift"] and not (drifted - {"confidence"}):
        return {
            "action": "review_mix",
            "text": "Inputs look normal but the predicted Bloom's mix moved: prior (label) shift. "
            "Check whether the question mix changed on purpose. If it did, the drop in accuracy "
            "comes from classes the model is weaker on; retrain with class weights only after review.",
        }
    if signals["performance"]:
        return {
            "action": "retrain",
            "text": "Inputs look similar, but accuracy on new, unseen questions dropped below the "
            "golden-set baseline: concept drift. Retrain with the newer labelled papers and "
            "compare on the golden set.",
        }
    if status == "drift":
        names = ", ".join(sorted(f.replace("_", " ") for f in drifted)) or "the multivariate test"
        return {
            "action": "investigate",
            "text": f"Drift on {names} does not match a known pattern. Inspect samples from the "
            "window and find the source before choosing to retrain.",
        }
    return {
        "action": "watch",
        "text": "A single feature moved, below the alarm threshold. Keep watching the next windows.",
    }


# ── Orchestration + logging ───────────────────────────────────────────────────


def run(mode: str, severity: float = 0.6, seed: int | None = None) -> dict[str, Any]:
    cfg = load_config()
    seed = cfg["seed"] if seed is None else int(seed)
    size = cfg["drift"]["window_size"]
    t0 = time.time()
    window = build_window(mode, severity, size, seed)
    if len(window) < 10:
        raise ValueError("Window too small. Send at least 10 questions to /phase3/classify first.")
    report = detect(window, seed)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    report.update(
        {
            "run_id": run_id,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "mode_label": MODE_LABELS.get(mode, mode),
            "severity": severity,
            "seed": seed,
            "seconds": round(time.time() - t0, 2),
            "sample": [
                {"question": r["question"][:220], "source": r.get("source", "")}
                for r in window
                if r.get("source") not in ("clean", None)
            ][:5],
        }
    )
    _persist(report)
    if report["recommendation"]["action"] == "retrain":
        _queue_for_review(report, window)
    return report


def _queue_for_review(report: dict[str, Any], window: list[dict[str, Any]]) -> None:
    """Keep the drifted questions that carry a printed Bloom's level for the drift-reviewed recipe.

    Standing in for faculty review: each drifted question is a real paper question in a new
    style, so its printed level is the reviewed label. Golden-set questions are filtered out
    later, when the recipe builds its training data.
    """
    rows = [
        {k: v for k, v in r.items() if k != "source"} | {"drift_style": r.get("source")}
        for r in window
        if r.get("source") not in ("clean", None) and r.get("blooms_level") and r.get("id")
    ]
    if not rows:
        return
    d = state_dir() / "drift"
    d.mkdir(exist_ok=True)
    (d / "review_queue.json").write_text(
        json.dumps(
            {
                "run_id": report["run_id"],
                "mode": report["mode"],
                "severity": report["severity"],
                "rows": rows,
            },
            indent=1,
        )
    )


def _persist(report: dict[str, Any]) -> None:
    d = state_dir() / "drift"
    d.mkdir(exist_ok=True)
    (d / f"{report['run_id']}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        k: report[k]
        for k in (
            "run_id",
            "ts",
            "mode",
            "severity",
            "status",
            "drift_share",
            "domain_auc",
            "model_version",
        )
    }
    summary["window_accuracy"] = (report.get("performance") or {}).get("window_accuracy")
    summary["action"] = report["recommendation"]["action"]
    with open(state_dir() / "drift_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")

    with _LOCK:
        LATEST.update(
            {
                "drift_share": report["drift_share"],
                "domain_auc": report["domain_auc"],
                "drift_detected": 1.0 if report["status"] == "drift" else 0.0,
                "window_accuracy": float(summary["window_accuracy"] or 0.0),
            }
        )

    # MLflow + TensorBoard logging is slow (TensorBoard imports torch), so it runs off the
    # request thread. A lock keeps the runs in order.
    threading.Thread(target=_log_sinks, args=(report,), daemon=True).start()
    if report["status"] != "stable":
        audit.record(
            "drift.alarm" if report["status"] == "drift" else "drift.warning",
            "monitoring-service",
            {
                "run_id": report["run_id"],
                "mode": report["mode"],
                "drift_share": report["drift_share"],
                "domain_auc": report["domain_auc"],
                "model_version": report["model_version"],
                "recommended_action": report["recommendation"]["action"],
            },
        )


_SINK_LOCK = threading.Lock()


def _log_sinks(report: dict[str, Any]) -> None:
    with _SINK_LOCK:
        _log_mlflow(report)
        _log_tensorboard(report)


def _log_mlflow(report: dict[str, Any]) -> None:
    try:
        mlflow = versioning._mlflow()
        exp = mlflow.get_experiment_by_name("questioncraft_phase3_monitoring")
        exp_id = (
            exp.experiment_id
            if exp
            else mlflow.create_experiment(
                "questioncraft_phase3_monitoring",
                artifact_location=(versioning.artifact_root() / "monitoring").as_uri(),
            )
        )
        with mlflow.start_run(
            experiment_id=exp_id, run_name=f"drift-{report['mode']}-{report['run_id']}"
        ):
            mlflow.log_params(
                {
                    "mode": report["mode"],
                    "severity": report["severity"],
                    "model_version": report["model_version"],
                }
            )
            m = {"drift_share": report["drift_share"], "domain_auc": report["domain_auc"]}
            m.update({f"psi_{f['feature']}": f["psi"] for f in report["features"]})
            if report.get("performance"):
                m["window_accuracy"] = report["performance"]["window_accuracy"]
            mlflow.log_metrics(m)
            mlflow.set_tag("status", report["status"])
            mlflow.log_dict(report, "drift_report.json")
    except Exception as e:  # pragma: no cover - monitoring must not break serving
        logger.warning("MLflow drift logging failed: %s", e)


def _log_tensorboard(report: dict[str, Any]) -> None:
    """Write scalars with TensorBoard's own event writer (torch's SummaryWriter pulls in
    TensorFlow and costs ~30 s on first use). View with: tensorboard --logdir reports/phase3/tensorboard
    """
    try:
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
    except Exception:  # pragma: no cover - tensorboard optional
        return
    step = sum(1 for _ in open(state_dir() / "drift_history.jsonl", encoding="utf-8"))
    scalars = {"drift/share": report["drift_share"], "drift/domain_auc": report["domain_auc"]}
    scalars.update({f"psi/{f['feature']}": f["psi"] for f in report["features"]})
    if report.get("performance"):
        scalars["performance/window_accuracy"] = report["performance"]["window_accuracy"]
    w = EventFileWriter(str(state_dir() / "tensorboard"))
    w.add_event(
        Event(
            wall_time=time.time(),
            step=step,
            summary=Summary(
                value=[Summary.Value(tag=k, simple_value=float(v)) for k, v in scalars.items()]
            ),
        )
    )
    w.close()


def history(limit: int = 50) -> list[dict[str, Any]]:
    p = state_dir() / "drift_history.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
    return rows[-limit:]


def latest_report() -> dict[str, Any] | None:
    d = state_dir() / "drift"
    files = sorted(d.glob("*.json")) if d.exists() else []
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None
