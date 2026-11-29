"""
src/serving/phase2_view.py
==========================
Phase 2 state for the dashboard, read live from the same sources Phase 2 uses:

* MLflow registry: the three Phase 2 models (difficulty, Bloom's, CT) with every version,
  stage, run metrics (in-domain test, 5-fold CV, RVCE held-out) and tags
* the six Phase 2 quality gates (ModelRegistryManager.evaluate_promotion) per model
* serving: versions the API is serving, canary version and ratio (blue-green / canary)
* the 11 ML artifacts (src/registry/artifacts.verify_all)
* traffic counters exported to Prometheus
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("questioncraft.serving.phase2_view")

ROOT = Path(__file__).resolve().parents[2]
LABELS = {"difficulty": "Difficulty", "blooms": "Bloom's level", "ct": "Computational thinking"}
KEY_METRICS = [
    ("test_accuracy", "Accuracy"),
    ("test_f1_macro", "F1 macro"),
    ("test_f1_micro", "F1 micro"),
    ("cv_f1_macro_mean", "CV F1"),
    ("cv_f1_macro_std", "CV std"),
    ("rvce_accuracy", "RVCE acc."),
    ("rvce_f1_micro", "RVCE F1 micro"),
    ("rvce_majority_baseline_accuracy", "Baseline"),
]


def _tracking_uri(_model_store=None) -> str:
    """Phase 2 and Phase 3 share one MLflow store (configs/phase3_config.yaml or env)."""
    from src.phase3.versioning import tracking_uri

    return tracking_uri()


def _versions(client, name: str) -> list[dict[str, Any]]:
    try:
        alias_map = client.get_registered_model(name).aliases or {}
    except Exception:
        alias_map = {}
    out = []
    for v in client.search_model_versions(f"name='{name}'"):
        try:
            run = client.get_run(v.run_id)
            metrics, params = run.data.metrics, run.data.params
            run_name = run.info.run_name
        except Exception:
            metrics, params, run_name = {}, {}, ""
        out.append(
            {
                "version": int(v.version),
                "stage": v.current_stage,
                "run_name": (v.tags or {}).get("run_name") or run_name,
                "model_type": (v.tags or {}).get("model_type") or params.get("model_type", ""),
                "data_hash": ((v.tags or {}).get("data_hash") or params.get("data_hash", ""))[:8],
                "train_size": params.get("train_size"),
                "phase": (v.tags or {}).get("phase") or params.get("phase", ""),
                "description": v.description or "",
                "aliases": sorted(a for a, ver in alias_map.items() if str(ver) == str(v.version)),
                "created": int(v.creation_timestamp),
                "metrics": {k: round(float(metrics[k]), 4) for k, _ in KEY_METRICS if k in metrics},
            }
        )
    return sorted(out, key=lambda r: r["version"], reverse=True)


def _experiments(client) -> list[dict[str, Any]]:
    out = []
    for exp in client.search_experiments():
        if not exp.name.startswith("questioncraft"):
            continue
        runs = client.search_runs([exp.experiment_id], max_results=500)
        phase = "Phase 3" if "phase3" in exp.name else "Phase 1-2"
        out.append({"name": exp.name, "runs": len(runs), "phase": phase})
    return sorted(out, key=lambda e: e["name"])


def _read(name: str) -> dict | None:
    import json

    p = ROOT / "reports" / "phase2" / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def proof_reports() -> dict[str, Any]:
    """Summaries of the Phase 2 proof reports exported on the phase2-deployment branch."""
    out: dict[str, Any] = {}
    if q := _read("quality_gates"):
        out["quality_gates"] = {
            "generated_at": q["generated_at"],
            "policy": q["quality_gate_policy"],
            "decisions": {
                k: {
                    "candidate": e["candidate_version"],
                    "production": e["production_version"],
                    "passed": e["gates_passed"],
                    "total": e["total_gates_checked"],
                    "decision": e["promotion_decision"],
                }
                for k, e in q["evaluations"].items()
            },
        }
    if d := _read("data_validation"):
        out["data_validation"] = {
            "dataset": d["dataset_evaluated"],
            "raw": f"{d['raw_data_summary']['checks_passed']}/{d['raw_data_summary']['total_tests']}",
            "cleaned": f"{d['cleaned_data_summary']['checks_passed']}/{d['cleaned_data_summary']['total_tests']}",
            "remediation": d["automated_remediation_summary"],
            "checks": [
                {"test": t["test"], "passed": t["passed"], "message": t["message"]}
                for t in d["cleaned_data_summary"]["test_details"]
            ],
        }
    if c := _read("cicd_test_report"):
        out["cicd"] = {
            "tests": c["automated_test_suite"],
            "lint": {k: v["status"] for k, v in c["code_quality_checks"].items()},
            "smoke": c["docker_container_smoke_test"]["smoke_test_assertion"],
        }
    if f := _read("fastapi_inference_audit"):
        out["inference_audit"] = {
            k: v.get("status_code") for k, v in f["endpoints_audited"].items()
        }
    if m := _read("ml_artifacts_manifest"):
        out["artifacts_manifest"] = m["verification_summary"]
    if r := _read("model_registry"):
        out["registry_export"] = {
            "generated_at": r["generated_at"],
            "tracking_uri": r["tracking_uri"],
        }
    return out


def _phase3_summary() -> dict[str, Any]:
    try:
        from src.phase3 import versioning

        vs = versioning.list_versions()
        prod = next((v["version"] for v in vs if v["stage"] == "Production"), None)
        return {"model": versioning._name(), "versions": len(vs), "production": prod}
    except Exception:
        return {}


def overview(model_store) -> dict[str, Any]:
    from src.registry.model_manager import REGISTRY_MODELS, ModelRegistryManager

    uri = _tracking_uri(model_store)
    mgr = ModelRegistryManager(uri)
    models = []
    for key, name in REGISTRY_MODELS.items():
        entry: dict[str, Any] = {
            "key": key,
            "label": LABELS[key],
            "registry_name": name,
            "versions": [],
            "gates": None,
            "serving": (model_store.model_versions.get(key) if model_store else None),
            "canary": (model_store.canary_versions.get(key) if model_store else None),
            "loaded": bool(model_store and model_store.is_loaded(key)),
        }
        try:
            entry["versions"] = _versions(mgr.client, name)
        except Exception as e:
            logger.debug("No registry entry for %s: %s", name, e)
        if any(v["stage"] == "Staging" for v in entry["versions"]):
            try:
                g = mgr.evaluate_promotion(key)
                entry["gates"] = {
                    "candidate": g.get("candidate_version"),
                    "production": g.get("production_version"),
                    "passed": g.get("all_passed"),
                    "checks": [
                        {
                            "gate": c["gate"],
                            "passed": bool(c["passed"]),
                            "value": c.get("actual"),
                            "rule": c.get("message", ""),
                        }
                        for c in g.get("details", [])
                    ],
                }
            except Exception as e:
                entry["gates"] = {"error": str(e)}
        models.append(entry)

    try:
        experiments = _experiments(mgr.client)
    except Exception:
        experiments = []

    try:
        from src.registry.artifacts import verify_all

        artifacts = verify_all(ROOT, uri)
    except Exception as e:
        artifacts = [{"number": 0, "name": "Artifact check failed", "ok": False, "detail": str(e)}]

    from src.serving import app as app_module

    ratio = model_store._canary_ratio if model_store else 0.0
    return {
        "proof": proof_reports(),
        "phase3": _phase3_summary(),
        "tracking_uri": uri.split("///")[-1] if uri.startswith("sqlite") else uri,
        "registered": sum(1 for m in models if m["versions"]),
        "models": models,
        "experiments": experiments,
        "deployment": {
            "canary_ratio": ratio,
            "canary_available": bool(model_store and model_store.canary_versions),
            "strategy": (
                "production-only"
                if ratio == 0
                else ("blue-green-cutover" if ratio == 1 else f"canary {ratio * 100:.0f}%")
            ),
        },
        "artifacts": artifacts,
        "traffic": {
            "requests": dict(app_module._request_count),
            "predictions": dict(app_module._prediction_count),
        },
        # The honest-evaluation table from QuestionCraft_Phase2_Report.pdf (for reference).
        "reported": [
            {
                "model": "Difficulty: LR (Production)",
                "in_domain": "acc 0.92 · F1 0.66",
                "rvce": "acc 0.41",
                "baseline": "0.46",
            },
            {
                "model": "Difficulty: XGBoost (Staging)",
                "in_domain": "acc 0.95 · F1 0.69",
                "rvce": "acc 0.46",
                "baseline": "0.46",
            },
            {
                "model": "Bloom's level",
                "in_domain": "acc 0.58",
                "rvce": "acc 0.24",
                "baseline": "0.47",
            },
            {
                "model": "CT skills (multi-label)",
                "in_domain": "F1-micro 0.70",
                "rvce": "F1-micro 0.36",
                "baseline": "–",
            },
        ],
    }
