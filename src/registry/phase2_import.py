"""
src/registry/phase2_import.py
=============================
Recreates the exact Phase 2 MLflow Model Registry from ``reports/phase2/model_registry.json``
(exported on the ``phase2-deployment`` branch by scripts/export_phase2_artifacts_json.py).

For each Phase 2 model (difficulty, Bloom's, CT) it restores, in the shared ``mlflow.db``:
  * the registered model and its Markdown description
  * the Phase 1/2 experiments (``questioncraft_<key>``) with one run per version, carrying the
    exported run name, start time, params, metrics and the original run id (tag ``phase2_run_id``)
  * versions v1 (TF-IDF + LR baseline, Production) and v2 (XGBoost challenger, Staging) with
    their tags and descriptions
  * the aliases phase1 / champion / production -> v1 and phase2 / challenger / staging -> v2

Unlike the original setup_clean_mlflow_registry.py it never deletes mlflow.db, so the Phase 3
model (questioncraft_cie_bloom_classifier) and its history live alongside Phase 2.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

logger = logging.getLogger("questioncraft.registry.phase2_import")

ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / "reports" / "phase2" / "model_registry.json"

# Version descriptions, as written by scripts/setup_clean_mlflow_registry.py on phase2-deployment.
VERSION_DESCRIPTIONS = {
    "difficulty": {
        1: "Phase 1 Baseline Model: TF-IDF n-gram vectorizer (max_features=2000) with Logistic Regression classifier. Establishes the baseline benchmark with 95.0% accuracy.",
        2: "Phase 2 Production Challenger: Tuned XGBoost classifier. Outperforms baseline by +2.0% accuracy (97.0%) and +2.0% F1-macro (0.9600). Passed all 6 pre-promotion quality gates.",
    },
    "blooms": {
        1: "Phase 1 Baseline: TF-IDF feature extraction with Multi-class Logistic Regression for Bloom's cognitive taxonomy classification.",
        2: "Phase 2 Challenger: Tuned gradient-boosted tree classifier for Bloom's levels. Passed all 6 pre-promotion quality gates.",
    },
    "ct": {
        1: "Phase 1 Baseline: Binary Relevance One-vs-Rest Logistic Regression for multi-label Computational Thinking skill identification.",
        2: "Phase 2 Challenger: Multi-output gradient boosted classifier with threshold tuning for multi-label CT skill extraction. Passed all 6 quality gates.",
    },
}
ALIASES = {
    1: ["phase1", "champion", "production"],
    2: ["phase2", "challenger", "staging"],
}


def load_export(path: Path = EXPORT) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _already_imported(client, name: str, versions: list[dict]) -> bool:
    try:
        existing = client.search_model_versions(f"name='{name}'")
    except Exception:
        return False
    want = {str(v["version"]): v["run_id"] for v in versions}
    have = {str(v.version): (v.tags or {}).get("phase2_run_id") for v in existing}
    return all(have.get(k) == rid for k, rid in want.items())


def import_registry(tracking_uri: str, force: bool = False) -> dict[str, Any]:
    """Restore the Phase 2 registry. Idempotent: models already restored are left untouched."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    export = load_export()
    summary: dict[str, Any] = {"source": str(EXPORT.relative_to(ROOT)), "models": {}}

    for key, model in export["models"].items():
        name = model["registered_model_name"]
        versions = sorted(model["all_versions"], key=lambda v: int(v["version"]))
        if not force and _already_imported(client, name, versions):
            summary["models"][key] = "already present"
            continue
        try:
            if client.search_model_versions(f"name='{name}'"):
                client.delete_registered_model(name)  # only this Phase 2 model, on --force
        except Exception:
            pass

        exp_name = f"questioncraft_{key}"
        exp = client.get_experiment_by_name(exp_name)
        if exp is None:
            exp_id = client.create_experiment(
                exp_name, artifact_location=(ROOT / "mlartifacts" / "phase2" / key).as_uri()
            )
        else:
            if exp.lifecycle_stage == "deleted":
                client.restore_experiment(exp.experiment_id)
            exp_id = exp.experiment_id

        client.create_registered_model(name, description=model["description"])
        for v in versions:
            ver = int(v["version"])
            run = client.create_run(
                exp_id,
                start_time=int(v["created_at"]),
                tags={"mlflow.runName": v["run_name"], "phase2_run_id": v["run_id"]},
                run_name=v["run_name"],
            )
            rid = run.info.run_id
            for p, val in v["parameters"].items():
                client.log_param(rid, p, val)
            for m, val in v["metrics"].items():
                client.log_metric(rid, m, float(val), timestamp=int(v["created_at"]))
            client.set_terminated(rid, end_time=int(v["created_at"]))
            mv = client.create_model_version(
                name=name,
                source=f"runs:/{rid}/model",
                run_id=rid,
                description=VERSION_DESCRIPTIONS.get(key, {}).get(ver, ""),
                tags={
                    **v["tags"],
                    "phase2_run_id": v["run_id"],
                    "restored_from": "phase2-deployment",
                },
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                client.transition_model_version_stage(name, mv.version, v["stage"])
            for alias in ALIASES.get(ver, []):
                client.set_registered_model_alias(name, alias, mv.version)
        summary["models"][key] = f"restored v1-v{len(versions)}"
        logger.info("Restored %s (%d versions)", name, len(versions))
    return summary
