"""
src/phase3/versioning.py
========================
Model versioning for the Phase 3 Bloom's classifier on the MLflow Model Registry.

Every retrain creates a new registered version carrying:
  * the recipe that produced it (and the reason it exists),
  * the MD5 fingerprint of its training data,
  * metrics on the same fixed golden set, so versions are directly comparable,
  * a model card (JSON artifact) and a lineage pointer to its parent version.

Lifecycle: None -> Staging (after training) -> Production (only if every gate passes)
-> Archived (when replaced). Rollback re-instates the latest Archived version.
MLflow aliases ``champion`` / ``challenger`` mirror the Production / Staging stages.
"""

from __future__ import annotations

import json
import logging
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.phase3 import audit
from src.phase3.bloom_model import build_pipeline, golden_split, recipe_data
from src.phase3.corpus import ROOT, data_hash, load_config, state_dir

logger = logging.getLogger("questioncraft.phase3.versioning")
warnings.filterwarnings("ignore", category=FutureWarning, module="mlflow")

_LOCK = threading.RLock()
PIP_REQUIREMENTS = ["scikit-learn", "numpy", "scipy", "cloudpickle"]
_MODEL_CACHE: dict[str, Any] = {}


def tracking_uri() -> str:
    uri = load_config()["mlflow_tracking_uri"]
    if uri.startswith("sqlite:///") and not Path(uri[10:]).is_absolute():
        uri = "sqlite:///" + (ROOT / uri[10:]).as_posix()
    return uri


def artifact_root() -> Path:
    """MLflow artifact root: repo mlartifacts/, or inside an isolated state dir (tests)."""
    import os

    if os.getenv("QC_PHASE3_MLFLOW_URI"):
        return state_dir() / "mlartifacts"
    return ROOT / "mlartifacts"


def _mlflow():
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    return mlflow


def _client():
    return _mlflow().tracking.MlflowClient()


def _name() -> str:
    return load_config()["model"]["registry_name"]


def _experiment_id() -> str:
    mlflow = _mlflow()
    name = load_config()["model"]["experiment"]
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        return mlflow.create_experiment(
            name, artifact_location=(artifact_root() / "phase3").as_uri()
        )
    return exp.experiment_id


# ── Read side ─────────────────────────────────────────────────────────────────


def list_versions() -> list[dict[str, Any]]:
    """All versions, newest first, with stage, tags and golden-set metrics."""
    client = _client()
    try:
        versions = client.search_model_versions(f"name='{_name()}'")
    except Exception:
        return []
    try:
        alias_map = client.get_registered_model(_name()).aliases or {}
    except Exception:
        alias_map = {}
    out = []
    for v in versions:
        try:
            metrics = client.get_run(v.run_id).data.metrics
        except Exception:
            metrics = {}
        out.append(
            {
                "version": int(v.version),
                "stage": v.current_stage,
                "run_id": v.run_id,
                "created": int(v.creation_timestamp),
                "tags": dict(v.tags or {}),
                "aliases": sorted(a for a, ver in alias_map.items() if str(ver) == str(v.version)),
                "metrics": {k: round(float(val), 4) for k, val in metrics.items()},
            }
        )
    return sorted(out, key=lambda r: r["version"], reverse=True)


def version_in(stage: str) -> dict[str, Any] | None:
    for v in list_versions():
        if v["stage"] == stage:
            return v
    return None


def _artifact_dir(version: int) -> Path | None:
    uri = _client().get_model_version_download_uri(_name(), str(version))
    return Path(url2pathname(urlparse(uri).path)) if uri.startswith("file:") else None


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_version(version: int):
    """Load a registered version's pickled pipeline, after an integrity check.

    The registry resolves version -> artifact location. The pickle's SHA-256 must match the
    ``artifact_sha256`` tag written at registration: unpickling runs code, so a swapped or
    edited file is refused. The pickle is read directly rather than through
    ``mlflow.sklearn.load_model``, which takes ~30 s on Windows.
    """
    mv = _client().get_model_version(_name(), str(version))
    key = f"{_name()}/{version}/{mv.run_id}"
    with _LOCK:
        if key not in _MODEL_CACHE:
            local = _artifact_dir(version)
            pkl = local / "model.pkl" if local is not None else None
            if pkl is not None and pkl.exists():
                expected = (mv.tags or {}).get("artifact_sha256")
                if expected and _sha256(pkl) != expected:
                    audit.record("model.integrity_failure", "serving", {"version": version})
                    raise RuntimeError(f"Artifact integrity check failed for v{version}")
                import cloudpickle

                with open(pkl, "rb") as f:
                    _MODEL_CACHE[key] = cloudpickle.load(f)
            else:  # remote artifact store: fall back to MLflow's loader
                _MODEL_CACHE[key] = _mlflow().sklearn.load_model(f"models:/{_name()}/{version}")
        return _MODEL_CACHE[key]


def production_model():
    """(model, version_number) for the current Production version, or (None, None)."""
    v = version_in("Production")
    if not v:
        return None, None
    return load_version(v["version"]), v["version"]


# ── Train / register ──────────────────────────────────────────────────────────


def train_version(recipe_key: str, triggered_by: str = "manual") -> dict[str, Any]:
    """Train one recipe, log the run to MLflow, register it and move it to Staging."""
    cfg = load_config()
    recipe = cfg["recipes"][recipe_key]
    seed = cfg["seed"]
    mlflow = _mlflow()

    with _LOCK:
        train_rows = recipe_data(recipe["data"], seed)
        _, golden = golden_split()
        X = [r["question"] for r in train_rows]
        y = [r["blooms_level"] for r in train_rows]
        Xg = [r["question"] for r in golden]
        yg = [r["blooms_level"] for r in golden]

        t0 = time.time()
        model = build_pipeline(recipe["features"], cfg["model"]["C"], seed).fit(X, y)
        train_seconds = time.time() - t0
        pred = model.predict(Xg)
        labels = sorted(set(yg) | set(pred))
        metrics = {
            "golden_accuracy": accuracy_score(yg, pred),
            "golden_f1_macro": f1_score(yg, pred, average="macro", zero_division=0),
            "golden_f1_weighted": f1_score(yg, pred, average="weighted", zero_division=0),
            "golden_mean_confidence": float(np.mean(model.predict_proba(Xg).max(axis=1))),
            "train_rows": float(len(train_rows)),
            "golden_rows": float(len(golden)),
            "train_seconds": train_seconds,
        }
        dhash = data_hash(train_rows)
        parent = version_in("Production")

        with mlflow.start_run(
            experiment_id=_experiment_id(), run_name=f"{recipe_key}-{int(time.time())}"
        ) as run:
            mlflow.log_params(
                {
                    "recipe": recipe_key,
                    "features": recipe["features"],
                    "data_spec": recipe["data"],
                    "C": cfg["model"]["C"],
                    "seed": seed,
                    "data_hash": dhash,
                }
            )
            mlflow.log_metrics(metrics)
            with tempfile.TemporaryDirectory() as td:
                cm = {
                    "labels": labels,
                    "matrix": confusion_matrix(yg, pred, labels=labels).tolist(),
                }
                Path(td, "golden_confusion_matrix.json").write_text(json.dumps(cm, indent=2))
                mlflow.log_artifacts(td, artifact_path="evaluation")
            info = mlflow.sklearn.log_model(
                model,
                name="model",
                registered_model_name=_name(),
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                # Pinned explicitly: MLflow's requirement inference costs ~30 s per call.
                pip_requirements=PIP_REQUIREMENTS,
            )
            version = int(info.registered_model_version)

        client = _client()
        tags = {
            "recipe": recipe_key,
            "reason": recipe["reason"],
            "features": recipe["features"],
            "data_spec": recipe["data"],
            "data_hash": dhash,
            "triggered_by": triggered_by,
            "parent_version": str(parent["version"]) if parent else "none",
            "golden_f1_macro": f"{metrics['golden_f1_macro']:.4f}",
            "golden_accuracy": f"{metrics['golden_accuracy']:.4f}",
        }
        local = _artifact_dir(version)
        if local is not None and (local / "model.pkl").exists():
            tags["artifact_sha256"] = _sha256(local / "model.pkl")
        for k, v in tags.items():
            client.set_model_version_tag(_name(), str(version), k, v)
        client.update_model_version(_name(), str(version), description=recipe["description"])
        _transition(version, "Staging")
        card = write_model_card(version, recipe_key, recipe, metrics, dhash, train_rows, parent)

    audit.record(
        "model.registered",
        "ml-engineer",
        {
            "model": _name(),
            "version": version,
            "recipe": recipe_key,
            "reason": recipe["reason"],
            "data_hash": dhash,
            "golden_f1_macro": round(metrics["golden_f1_macro"], 4),
            "stage": "Staging",
            "triggered_by": triggered_by,
            "run_id": run.info.run_id,
        },
    )
    return {"version": version, "metrics": metrics, "tags": tags, "model_card": card}


def _transition(version: int, stage: str) -> None:
    client = _client()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        client.transition_model_version_stage(
            _name(), str(version), stage, archive_existing_versions=False
        )
    # Aliases mirror stages: drop the ones this version no longer earns, then set its own.
    alias = {"Production": "champion", "Staging": "challenger"}.get(stage)
    try:
        current = client.get_registered_model(_name()).aliases or {}
        for a, v in current.items():
            if str(v) == str(version) and a != alias:
                client.delete_registered_model_alias(_name(), a)
        if alias:
            client.set_registered_model_alias(_name(), alias, str(version))
    except Exception:  # pragma: no cover - aliases need a newer MLflow
        pass


# ── Gates / promotion / rollback ──────────────────────────────────────────────


def evaluate_gates(version: int) -> dict[str, Any]:
    g = load_config()["gates"]
    cand = next((v for v in list_versions() if v["version"] == version), None)
    if cand is None:
        raise ValueError(f"Version {version} not found")
    prod = version_in("Production")
    m = cand["metrics"]
    f1 = m.get("golden_f1_macro", 0.0)
    checks = [
        {
            "gate": "Minimum F1-macro",
            "rule": f">= {g['min_f1_macro']:.2f}",
            "value": f1,
            "passed": f1 >= g["min_f1_macro"],
        },
        {
            "gate": "Minimum accuracy",
            "rule": f">= {g['min_accuracy']:.2f}",
            "value": m.get("golden_accuracy", 0.0),
            "passed": m.get("golden_accuracy", 0.0) >= g["min_accuracy"],
        },
        {
            "gate": "Golden-set size",
            "rule": f">= {g['min_golden_samples']}",
            "value": m.get("golden_rows", 0),
            "passed": m.get("golden_rows", 0) >= g["min_golden_samples"],
        },
        {
            "gate": "Training data fingerprint",
            "rule": "MD5 recorded",
            "value": cand["tags"].get("data_hash", "")[:8] or "missing",
            "passed": bool(cand["tags"].get("data_hash")) or not g["require_data_hash"],
        },
    ]
    if prod and prod["version"] != version:
        pf1 = prod["metrics"].get("golden_f1_macro", 0.0)
        checks.append(
            {
                "gate": "No regression vs Production",
                "rule": f"F1 drop <= {g['max_f1_regression']:.2f} (prod v{prod['version']} = {pf1:.3f})",
                "value": round(f1 - pf1, 4),
                "passed": f1 >= pf1 - g["max_f1_regression"],
            }
        )
    return {
        "version": version,
        "production_version": prod["version"] if prod else None,
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


def promote(version: int, approver: str = "course-coordinator") -> dict[str, Any]:
    with _LOCK:
        result = evaluate_gates(version)
        if not result["passed"]:
            audit.record(
                "model.promotion_refused",
                approver,
                {
                    "version": version,
                    "failed": [c["gate"] for c in result["checks"] if not c["passed"]],
                },
            )
            return {**result, "promoted": False}
        prev = version_in("Production")
        if prev and prev["version"] != version:
            _retire(prev["version"])
        _transition(version, "Production")
    audit.record(
        "model.promoted",
        approver,
        {
            "version": version,
            "replaced": prev["version"] if prev else None,
            "gates": "all passed",
        },
    )
    return {**result, "promoted": True, "replaced": prev["version"] if prev else None}


def _retire(version: int) -> None:
    """Archive a version that was serving, and remember when, so rollback can find it."""
    _client().set_model_version_tag(
        _name(), str(version), "retired_from_production", str(time.time())
    )
    _transition(version, "Archived")


def rollback(approver: str = "course-coordinator") -> dict[str, Any]:
    """Re-instate the version that served Production most recently before the current one.

    Only versions that actually served are eligible: a candidate archived after failing its
    gates must never come back through a rollback.
    """
    with _LOCK:
        current = version_in("Production")
        served = [
            v
            for v in list_versions()
            if v["stage"] == "Archived" and v["tags"].get("retired_from_production")
        ]
        if not served:
            return {"rolled_back": False, "reason": "No previously served version to restore."}
        target = max(served, key=lambda v: float(v["tags"]["retired_from_production"]))
        if current:
            _retire(current["version"])
        _transition(target["version"], "Production")
    audit.record(
        "model.rolled_back",
        approver,
        {"from": current["version"] if current else None, "to": target["version"]},
    )
    return {
        "rolled_back": True,
        "from": current["version"] if current else None,
        "to": target["version"],
    }


def archive(version: int, approver: str = "ml-engineer") -> None:
    _transition(version, "Archived")
    audit.record("model.archived", approver, {"version": version})


# ── Model card ────────────────────────────────────────────────────────────────


def write_model_card(version, recipe_key, recipe, metrics, dhash, rows, parent) -> dict:
    subjects: dict[str, int] = {}
    for r in rows:
        subjects[r["subject"]] = subjects.get(r["subject"], 0) + 1
    card = {
        "model": _name(),
        "version": version,
        "recipe": recipe_key,
        "why_this_version_exists": recipe["reason"],
        "description": recipe["description"],
        "intended_use": (
            "Second-opinion check of the Bloom's level of generated AI254TA exam questions. "
            "Disagreements are flagged for faculty review; the model never sets a BT "
            "level on a released paper by itself."
        ),
        "out_of_scope": [
            "Grading student answers",
            "Any decision about an individual student",
            "Courses whose papers are not in the training pool",
        ],
        "training_data": {
            "source": "Bloom's levels printed on real RVCE AI254TA and HS251TA papers",
            "rows": len(rows),
            "by_subject": subjects,
            "md5": dhash,
            "personal_data": "None. Question text only; no student or faculty identifiers.",
        },
        "evaluation": {k: round(float(v), 4) for k, v in metrics.items()},
        "limitations": [
            "Small labelled pool (about 300 questions); L5/L6 are rare, so their recall is low.",
            "Labels are the BT column chosen by individual setters and are not always consistent.",
        ],
        "lineage": {"parent_version": parent["version"] if parent else None},
        "owners": {
            "model_owner": "ML engineer (QuestionCraft team)",
            "approver": "Course coordinator, AI254TA",
            "data_owner": "Department exam cell",
        },
    }
    d = state_dir() / "model_cards"
    d.mkdir(exist_ok=True)
    (d / f"v{version}.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def model_card(version: int) -> dict | None:
    p = state_dir() / "model_cards" / f"v{version}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def bootstrap() -> dict[str, Any]:
    """Make sure a Production version exists (baseline-2022 as v1)."""
    if version_in("Production"):
        return {"bootstrapped": False}
    res = train_version("baseline-2022", triggered_by="bootstrap")
    promote(res["version"], approver="course-coordinator")
    return {"bootstrapped": True, "version": res["version"]}
