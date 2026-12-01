"""
src/serving/phase3_routes.py
============================
Phase 3 REST API (drift, versioning, paper generation, governance) and the dashboard.

Endpoints are plain ``def`` so FastAPI runs them in its thread pool: training,
drift statistics and the MILP solve are CPU-bound and must not block the event loop.
"""

from __future__ import annotations

import logging
import os
import secrets
import socket
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

logger = logging.getLogger("questioncraft.serving.phase3")
router = APIRouter(prefix="/phase3", tags=["Phase 3"])
STATIC = Path(__file__).resolve().parent / "static"
_BOOT = {"state": "idle", "error": None}
_BOOT_LOCK = threading.Lock()


class DriftRequest(BaseModel):
    mode: str = "temporal"
    severity: float = Field(0.6, ge=0.0, le=1.0)
    seed: int | None = None


class TrainRequest(BaseModel):
    recipe: str
    triggered_by: str = "dashboard"


class PaperRequest(BaseModel):
    exam: str = "CIE-2"
    seed: int | None = None
    date: str | None = None
    session: str | None = Field(None, max_length=60)
    units: list[int] | None = Field(None, max_length=5)


class ReviewRequest(BaseModel):
    decision: str = Field("approve", pattern="^(approve|reject)$")
    note: str = Field("", max_length=500)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


class ClassifyRequest(BaseModel):
    question_text: str = Field(..., min_length=5, max_length=2000)


def _ensure_ready() -> None:
    from src.phase3 import versioning

    if versioning.version_in("Production") is None:
        raise HTTPException(409, "No Production model yet. POST /phase3/bootstrap first.")


def bootstrap_async() -> None:
    """Called on API startup: make sure v1 exists without delaying startup."""

    def _run():
        with _BOOT_LOCK:
            _BOOT["state"] = "running"
            try:
                from src.phase3 import versioning
                from src.registry.phase2_import import EXPORT, import_registry

                # Same registry as development: the Phase 2 models next to Phase 3's.
                if EXPORT.exists():
                    import_registry(versioning.tracking_uri())
                versioning.bootstrap()
                versioning.production_model()  # warm the cache
                _BOOT["state"] = "ready"
            except Exception as e:  # pragma: no cover - surfaced in /phase3/overview
                logger.exception("Phase 3 bootstrap failed")
                _BOOT.update(state="error", error=str(e))

    threading.Thread(target=_run, daemon=True).start()


# ── Sign-in and role checks ───────────────────────────────────────────────────
_FAILS: dict[str, tuple[int, float]] = {}
_FAIL_LIMIT, _LOCK_SECONDS = 5, 60


def _current_user(request: Request) -> dict | None:
    from src.phase3 import auth

    token = request.cookies.get(auth.COOKIE)
    header = request.headers.get("authorization", "")
    if not token and header.lower().startswith("bearer "):
        token = header[7:]
    return auth.read_token(token)


def _require(request: Request, action: str) -> dict:
    """Signed-in user with permission for ``action``, else 401/403."""
    from src.phase3 import auth

    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "Cross-site request refused.")
    try:
        return auth.require(_current_user(request), action)
    except auth.AuthError as e:
        raise HTTPException(e.status, str(e)) from e


@router.post("/auth/login")
def login(body: LoginRequest, request: Request, response: Response):
    from src.phase3 import audit, auth

    fails, until = _FAILS.get(body.username, (0, 0.0))
    if until > time.time():
        raise HTTPException(429, "Too many failed attempts. Wait a minute and try again.")
    try:
        user = auth.authenticate(body.username, body.password)
    except auth.AuthError as e:
        fails += 1
        _FAILS[body.username] = (
            (0, time.time() + _LOCK_SECONDS) if fails >= _FAIL_LIMIT else (fails, 0.0)
        )
        audit.record(
            "auth.failed", "anonymous", {"username": body.username[:64]}, actor="anonymous"
        )
        raise HTTPException(e.status, str(e)) from e
    _FAILS.pop(body.username, None)
    response.set_cookie(
        auth.COOKIE,
        auth.issue_token(user),
        max_age=auth.SESSION_SECONDS,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
        path="/",
    )
    with audit.acting_as(user):
        audit.record("auth.signed_in", user["role"], {})
    return _me_payload(user)


@router.post("/auth/logout")
def logout(request: Request, response: Response):
    from src.phase3 import audit, auth

    user = _current_user(request)
    if user:
        with audit.acting_as(user):
            audit.record("auth.signed_out", user["role"], {})
    response.delete_cookie(auth.COOKIE, path="/")
    return {"signed_in": False}


def _me_payload(user: dict | None) -> dict:
    from src.phase3 import auth

    if not user:
        return {"signed_in": False, "permissions": []}
    return {
        "signed_in": True,
        **user,
        "role_label": auth.ROLE_LABELS.get(user["role"], user["role"]),
        "permissions": sorted(a for a, roles in auth.PERMISSIONS.items() if user["role"] in roles),
    }


@router.get("/auth/me")
def me(request: Request):
    return _me_payload(_current_user(request))


@router.get("/auth/roles")
def roles():
    """Which roles may perform each protected action (shown on disabled buttons)."""
    from src.phase3 import auth

    return {a: sorted(auth.ROLE_LABELS[r] for r in rs) for a, rs in auth.PERMISSIONS.items()}


@router.post("/bootstrap")
def bootstrap():
    from src.phase3 import versioning

    return versioning.bootstrap()


# ── Overview / pipeline ───────────────────────────────────────────────────────


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            return True
    except OSError:
        return False


@router.get("/services")
def services():
    # Same variables docker-compose uses, for machines where the default port is taken.
    mlflow = int(os.getenv("MLFLOW_HOST_PORT") or 5000)
    grafana = int(os.getenv("GRAFANA_HOST_PORT") or 3000)
    return [
        {"name": "FastAPI (this service)", "port": 8000, "url": "/docs", "up": True},
        {
            "name": "MLflow UI",
            "port": mlflow,
            "url": f"http://localhost:{mlflow}",
            "up": _port_open(mlflow),
        },
        {
            "name": "TensorBoard",
            "port": 6006,
            "url": "http://localhost:6006",
            "up": _port_open(6006),
        },
        {
            "name": "Prometheus",
            "port": 9090,
            "url": "http://localhost:9090",
            "up": _port_open(9090),
        },
        {
            "name": "Grafana",
            "port": grafana,
            "url": f"http://localhost:{grafana}/d/questioncraft-mlops?refresh=10s",
            "up": _port_open(grafana),
        },
    ]


ACTION_WORDS = {
    "none": "keep serving",
    "retrain": "retrain",
    "fix_pipeline": "fix the input pipeline",
    "block_input": "block the input",
    "review_mix": "review the question mix",
    "investigate": "investigate",
    "watch": "keep watching",
}


def _dvc_raw() -> str:
    """Files and size recorded in data/raw.dvc (the Phase 1 data snapshot)."""
    import yaml

    try:
        out = yaml.safe_load(Path("data/raw.dvc").read_text())["outs"][0]
        return f"{out['nfiles']} files · {out['size'] / 1e6:.0f} MB under DVC"
    except Exception:
        return "data/raw.dvc not found"


def _lifecycle(p2: dict, prod, versions, latest_drift, papers, chain) -> list[dict]:
    """Phase 1 -> 3 as one pipeline. live=True means the value was read just now."""
    drift_word = (
        {"stable": "Stable", "warning": "Watch", "drift": "Drift caught"}[latest_drift["status"]]
        if latest_drift
        else "No check yet"
    )
    return [
        {
            "phase": "Phase 1",
            "title": "Build the data and models",
            "steps": [
                {
                    "name": "Data",
                    "tool": "DVC",
                    "what": "ARC, RACE, SciQ, Bloom's set and RVCE papers",
                    "metric": _dvc_raw(),
                    "live": True,
                },
                {
                    "name": "Features",
                    "tool": "NLTK · TF-IDF",
                    "what": "Readability, structure, Bloom's verbs, CT cues",
                    "metric": "48 features per question",
                    "live": False,
                },
                {
                    "name": "Models",
                    "tool": "scikit-learn · XGBoost · MLflow",
                    "what": "Difficulty, Bloom's level, CT skills, duplicates",
                    "metric": f"{p2['models']} classifiers in MLflow",
                    "live": True,
                },
            ],
        },
        {
            "phase": "Phase 2",
            "title": "Put them into production",
            "steps": [
                {
                    "name": "Quality gates",
                    "tool": "PyTest · gate rules",
                    "what": "Data checks and 6 promotion gates",
                    "metric": "6 gates before Production",
                    "live": False,
                },
                {
                    "name": "Registry",
                    "tool": "MLflow Model Registry",
                    "what": "Staging, Production, Archived",
                    "metric": f"{p2['production']} of {p2['models']} in Production",
                    "live": True,
                },
                {
                    "name": "Serving",
                    "tool": "FastAPI · Docker",
                    "what": "Blue-green and canary releases",
                    "metric": "API answering now",
                    "live": True,
                },
                {
                    "name": "Observability and CI/CD",
                    "tool": "Prometheus · Grafana · GitHub Actions",
                    "what": "Metrics, dashboards, tested image builds",
                    "metric": "Scraped every 10 s · image to GHCR",
                    "live": False,
                },
            ],
        },
        {
            "phase": "Phase 3",
            "title": "Operate and govern",
            "steps": [
                {
                    "name": "Drift",
                    "tool": "KS · PSI · domain classifier",
                    "what": "Induce drift, detect it, choose an action",
                    "metric": drift_word,
                    "live": True,
                    "href": "#drift",
                },
                {
                    "name": "Versions",
                    "tool": "MLflow registry · gates",
                    "what": "Every retrain has a reason and a model card",
                    "metric": (
                        f"{len(versions)} versions · v{prod['version']} live" if prod else "–"
                    ),
                    "live": True,
                    "href": "#versions",
                },
                {
                    "name": "Papers",
                    "tool": "SciPy MILP",
                    "what": "CIE 1–3 and SEE from the unit notes",
                    "metric": f"{len(papers)} generated",
                    "live": True,
                    "href": "#paper",
                },
                {
                    "name": "Governance",
                    "tool": "Audit chain · MLflow anchor",
                    "what": "Sign-off, fairness, official sources",
                    "metric": (
                        f"{chain['entries']} audited events"
                        if chain["valid"]
                        else f"Chain broken at #{chain['broken_at']}"
                    ),
                    "live": True,
                    "href": "#governance",
                },
            ],
        },
    ]


def _retrain_stage(last: dict | None, versions: list[dict], prod: dict | None) -> dict:
    """Say what happened to the latest retrain: promoted, waiting, or refused by the gates."""
    stage = {"key": "retrain", "name": "Retraining", "tool": "Recipe-driven retrain"}
    if not last:
        return {**stage, "status": "idle", "metric": "–", "detail": "No retrain yet"}
    v = next((x for x in versions if x["version"] == last["details"]["version"]), None)
    recipe = last["details"]["recipe"]
    prod_v = f"v{prod['version']}" if prod else "none"
    if v is None:
        return {**stage, "status": "idle", "metric": recipe, "detail": "Version not in registry"}
    if v["stage"] == "Production":
        return {
            **stage,
            "status": "ok",
            "metric": f"v{v['version']} live",
            "detail": f"{recipe} passed the gates and serves traffic",
        }
    if v["stage"] == "Staging":
        return {
            **stage,
            "status": "warn",
            "metric": f"v{v['version']} in Staging",
            "detail": f"{recipe} is waiting for gates and approval",
        }
    if v["tags"].get("retired_from_production"):
        return {
            **stage,
            "status": "ok",
            "metric": f"v{v['version']} retired",
            "detail": f"Replaced; Production is {prod_v}",
        }
    return {
        **stage,
        "status": "ok",
        "metric": f"v{v['version']} refused",
        "detail": f"Gates blocked {recipe}; Production stays {prod_v}",
    }


def _phase2_counts() -> dict:
    """Version counts for the three Phase 2 registry models (for the pipeline tiles)."""
    from src.phase3 import versioning
    from src.registry.model_manager import REGISTRY_MODELS

    out = {"models": 0, "versions": 0, "production": 0}
    client = versioning._client()
    for name in REGISTRY_MODELS.values():
        try:
            vs = client.search_model_versions(f"name='{name}'")
        except Exception:
            continue
        if vs:
            out["models"] += 1
            out["versions"] += len(vs)
            out["production"] += any(v.current_stage == "Production" for v in vs)
    return out


@router.get("/overview")
def overview():
    from src.phase3 import audit, drift, paper, versioning
    from src.phase3.bloom_model import golden_split
    from src.phase3.corpus import data_hash, labelled_pool, past_papers

    t0 = time.time()
    rows = past_papers()
    labelled = labelled_pool()
    versions = versioning.list_versions()
    p2 = _phase2_counts()
    prod = next((v for v in versions if v["stage"] == "Production"), None)
    staging = next((v for v in versions if v["stage"] == "Staging"), None)
    latest_drift = (drift.history(1) or [None])[-1]
    papers = paper.list_papers()
    chain = audit.verify()
    events = audit.read_all()
    last_retrain = next((e for e in reversed(events) if e["event"] == "model.registered"), None)
    _, golden = golden_split()
    empty = sum(1 for r in rows if not r["question"].strip())

    def st(ok: bool | None, warn: bool = False) -> str:
        return "idle" if ok is None else ("warn" if warn else ("ok" if ok else "fail"))

    stages = [
        {
            "key": "data",
            "name": "Data",
            "tool": "DVC · RVCE paper transcriptions",
            "status": "ok",
            "metric": f"{len(rows)} questions",
            "detail": f"{len(labelled)} carry a printed BT level · md5 {data_hash(labelled)[:8]}",
        },
        {
            "key": "validate",
            "name": "Validation",
            "tool": "Rule-based data checks",
            "status": st(empty == 0),
            "metric": f"{empty} empty rows",
            "detail": f"Golden set fixed at {len(golden)} questions",
        },
        {
            "key": "train",
            "name": "Training",
            "tool": "scikit-learn · MLflow tracking",
            "status": st(bool(versions)),
            "metric": f"{len(versions) + p2['versions']} versions",
            "detail": f"Phase 2: {p2['versions']} (difficulty, Bloom's, CT) · Phase 3: {len(versions)}",
        },
        {
            "key": "gates",
            "name": "Quality gates",
            "tool": "Promotion policy",
            "status": st(bool(prod)),
            "metric": f"v{prod['version']} passed" if prod else "–",
            "detail": "F1 floor, accuracy floor, no regression, data hash",
        },
        {
            "key": "registry",
            "name": "Registry",
            "tool": "MLflow Model Registry",
            "status": st(bool(prod)),
            "metric": f"{p2['models'] + (1 if versions else 0)} models",
            "detail": (
                f"Phase 2 in Production: {p2['production']}/3 · Phase 3 Prod "
                + (f"v{prod['version']}" if prod else "none")
            ),
        },
        {
            "key": "serve",
            "name": "Serving",
            "tool": "FastAPI · Docker",
            "status": st(bool(prod)),
            "metric": f"v{prod['version']} live" if prod else "–",
            "detail": f"POST /phase3/classify · {len(drift.LIVE_BUFFER)} live questions buffered",
        },
        {
            "key": "monitor",
            "name": "Monitoring",
            "tool": "KS · PSI · χ² · TensorBoard · Prometheus",
            # A detected drift is the monitor working, not failing: it is an alarm to act on.
            "status": (
                "idle"
                if not latest_drift
                else {"stable": "ok", "warning": "warn", "drift": "alert"}[latest_drift["status"]]
            ),
            "metric": (
                {"stable": "Stable", "warning": "Warning", "drift": "Drift caught"}[
                    latest_drift["status"]
                ]
                if latest_drift
                else "No runs"
            ),
            "detail": (
                f"{latest_drift['mode'].replace('_', ' ')} · next: "
                f"{ACTION_WORDS.get(latest_drift.get('action', ''), 'keep serving')}"
                if latest_drift
                else "Run a drift check"
            ),
        },
        _retrain_stage(last_retrain, versions, prod),
        {
            "key": "paper",
            "name": "Paper assembly",
            "tool": "SciPy MILP (HiGHS)",
            "status": st(bool(papers) or None),
            "metric": f"{len(papers)} papers",
            "detail": (
                f"Latest {papers[0]['paper_id']} · {papers[0]['status']}"
                if papers
                else "No paper yet"
            ),
        },
        {
            "key": "govern",
            "name": "Governance",
            "tool": "Hash-chained audit · model cards",
            "status": st(chain["valid"]),
            "metric": f"{chain['entries']} events",
            "detail": "Chain intact" if chain["valid"] else f"Broken at #{chain['broken_at']}",
        },
    ]
    return {
        "bootstrap": _BOOT,
        "stages": stages,
        "phases": _lifecycle(p2, prod, versions, latest_drift, papers, chain),
        "production": prod,
        "staging": staging,
        "latest_drift": latest_drift,
        "latest_paper": papers[0] if papers else None,
        "audit": chain,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }


# ── Inference + drift ─────────────────────────────────────────────────────────


@router.post("/classify")
def classify(body: ClassifyRequest):
    from src.phase3 import drift, release

    _ensure_ready()
    model, version, arm = release.route()
    proba = model.predict_proba([body.question_text])[0]
    classes = list(model.classes_)
    drift.LIVE_BUFFER.append(body.question_text)
    k = int(proba.argmax())
    return {
        "bloom_level": classes[k],
        "confidence": round(float(proba[k]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
        "model_version": version,
        "served_by": arm,
    }


@router.get("/drift/modes")
def drift_modes():
    from src.phase3.drift import MODE_LABELS, MODES

    return [{"mode": m, "label": MODE_LABELS[m]} for m in MODES]


@router.post("/drift/run")
def drift_run(body: DriftRequest):
    from src.phase3 import drift

    _ensure_ready()
    try:
        return drift.run(body.mode, body.severity, body.seed)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/drift/history")
def drift_history(limit: int = 50):
    from src.phase3 import drift

    return drift.history(limit)


@router.get("/drift/latest")
def drift_latest():
    from src.phase3 import drift

    return drift.latest_report() or {}


# ── Versioning ────────────────────────────────────────────────────────────────


@router.get("/recipes")
def recipes():
    from src.phase3.corpus import load_config

    return [{"key": k, **v} for k, v in load_config()["recipes"].items()]


@router.get("/versions")
def versions():
    from src.phase3 import versioning

    return versioning.list_versions()


@router.get("/versions/{version}/gates")
def version_gates(version: int):
    from src.phase3 import versioning

    return versioning.evaluate_gates(version)


@router.get("/versions/{version}/card")
def version_card(version: int):
    from src.phase3 import versioning

    card = versioning.model_card(version)
    if card is None:
        raise HTTPException(404, "No model card for this version")
    return card


@router.post("/versions/train")
def train(body: TrainRequest, request: Request):
    from src.phase3 import audit, versioning
    from src.phase3.corpus import load_config

    user = _require(request, "model.train")
    if body.recipe not in load_config()["recipes"]:
        raise HTTPException(400, f"Unknown recipe '{body.recipe}'")
    with audit.acting_as(user):
        res = versioning.train_version(body.recipe, triggered_by=f"{user['username']} (dashboard)")
    res["gates"] = versioning.evaluate_gates(res["version"])
    return res


@router.post("/versions/{version}/promote")
def promote(version: int, request: Request):
    from src.phase3 import audit, versioning

    user = _require(request, "model.promote")
    with audit.acting_as(user):
        return versioning.promote(version, approver=user["role"])


@router.post("/versions/rollback")
def rollback(request: Request):
    from src.phase3 import audit, versioning

    user = _require(request, "model.rollback")
    with audit.acting_as(user):
        return versioning.rollback(approver=user["role"])


# ── Release evidence: canary and post-release check ──────────────────────────


class CanaryRequest(BaseModel):
    version: int
    ratio: float = Field(0.2, gt=0, le=0.5)


@router.get("/canary")
def canary():
    from src.phase3 import release

    return release.canary_status()


@router.post("/canary/start")
def canary_start(body: CanaryRequest, request: Request):
    from src.phase3 import audit, release

    user = _require(request, "model.promote")
    try:
        with audit.acting_as(user):
            return release.start_canary(body.version, body.ratio, by=user["role"])
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/canary/stop")
def canary_stop(request: Request):
    from src.phase3 import audit, release

    user = _require(request, "model.promote")
    with audit.acting_as(user):
        return release.stop_canary(by=user["role"])


@router.post("/canary/evaluate")
def canary_evaluate():
    from src.phase3 import release

    try:
        return release.evaluate_canary()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/versions/release-check")
def release_check():
    from src.phase3 import release

    try:
        return release.release_check()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


# ── Papers ────────────────────────────────────────────────────────────────────


@router.post("/papers/generate")
def generate(body: PaperRequest, request: Request):
    from src.phase3 import audit, governance, paper
    from src.phase3.corpus import load_config

    _ensure_ready()
    cfg = load_config()
    if body.exam not in cfg["paper"]["exams"] and body.exam not in cfg["see"]["formats"]:
        raise HTTPException(400, f"Unknown exam '{body.exam}'")
    # No seed given -> a fresh one, so every click gives a different mix. The seed is stored
    # on the paper, so any paper can still be regenerated exactly.
    seed = body.seed if body.seed is not None else secrets.randbelow(100_000)
    # Drafting is open to everyone; a signed-in setter is recorded as the author.
    with audit.acting_as(_current_user(request)):
        try:
            p = paper.assemble(body.exam, seed, body.date, body.session, body.units)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e)) from e
    return {**p, "checks": governance.paper_checks(p)}


@router.get("/exams")
def exams():
    """Every paper format the generator can produce (CIE 1-3 and the SEE)."""
    from src.phase3.corpus import load_config

    cfg = load_config()
    out = [
        {
            "key": k,
            "label": {
                "CIE-1": "CIE 1 (Test - I)",
                "CIE-2": "CIE 2 (Test - II)",
                "CIE-3": "CIE 3 (Improvement Test)",
            }.get(k, k),
            "kind": "cie",
            "units_default": v["units"],
        }
        for k, v in cfg["paper"]["exams"].items()
    ]
    out += [
        {"key": k, "label": v["label"], "kind": "see", "session_default": v["session_default"]}
        for k, v in cfg["see"]["formats"].items()
    ]
    return out


@router.get("/papers")
def papers():
    from src.phase3 import paper

    return paper.list_papers()


@router.get("/papers/{paper_id}")
def get_paper(paper_id: str):
    from src.phase3 import governance, paper

    p = paper.load(paper_id)
    if p is None:
        raise HTTPException(404, "Paper not found")
    return {**p, "checks": governance.paper_checks(p)}


@router.get("/papers/{paper_id}/pdf")
def paper_pdf(paper_id: str):
    from src.phase3 import governance, paper
    from src.phase3.render import paper_pdf as render

    p = paper.load(paper_id)
    if p is None:
        raise HTTPException(404, "Paper not found")
    pdf = render(p, governance.paper_checks(p))
    return Response(
        pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{paper_id}.pdf"'},
    )


@router.post("/papers/{paper_id}/review")
def review(paper_id: str, body: ReviewRequest, request: Request):
    from src.phase3 import audit, paper

    user = _require(request, "paper.review")
    try:
        with audit.acting_as(user):
            return paper.approve(
                paper_id,
                user["role"],
                body.decision,
                body.note,
                reviewer=user["name"] or user["username"],
            )
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


# ── Governance ────────────────────────────────────────────────────────────────


@router.get("/phase2")
def phase2_overview():
    """Phase 2 models, gates, deployment, artifacts and traffic, read live (see phase2_view)."""
    from src.serving import app as app_module
    from src.serving.phase2_view import overview

    return overview(app_module.model_store)


@router.get("/governance")
def governance_overview():
    from src.phase3 import governance

    return governance.overview()


_REG_CACHE: dict[str, Any] = {"ts": 0.0, "lines": []}


def _registry_lines() -> list[str]:
    """questioncraft_registry_version{model,stage,phase}: version number per serving stage,
    for the three Phase 2 models and the Phase 3 model (cached 30 s; Prometheus scrapes every 5 s).
    """
    if time.time() - _REG_CACHE["ts"] < 30:
        return _REG_CACHE["lines"]
    lines = [
        "# HELP questioncraft_registry_version Registered model version in each stage",
        "# TYPE questioncraft_registry_version gauge",
    ]
    try:
        from src.phase3 import versioning
        from src.registry.model_manager import REGISTRY_MODELS

        client = versioning._client()
        names = [(n, "2") for n in REGISTRY_MODELS.values()] + [(versioning._name(), "3")]
        for name, phase in names:
            try:
                vs = client.search_model_versions(f"name='{name}'")
            except Exception:
                continue
            for v in vs:
                if v.current_stage in ("Production", "Staging"):
                    lines.append(
                        f'questioncraft_registry_version{{model="{name}",stage="{v.current_stage}",'
                        f'phase="{phase}"}} {int(v.version)}'
                    )
    except Exception as e:  # pragma: no cover - metrics must never fail
        logger.debug("registry gauge failed: %s", e)
    _REG_CACHE.update(ts=time.time(), lines=lines)
    return lines


def prometheus_lines() -> list[str]:
    """Phase 3 gauges appended to /metrics (scraped by Prometheus, shown in Grafana)."""
    from src.phase3 import drift

    if not drift.LATEST:  # after a restart, publish the last recorded run instead of nothing
        last = (drift.history(1) or [None])[-1]
        if last:
            drift.LATEST.update(
                drift_share=last["drift_share"],
                domain_auc=last["domain_auc"],
                drift_detected=1.0 if last["status"] == "drift" else 0.0,
                window_accuracy=float(last.get("window_accuracy") or 0.0),
            )
    out: list[str] = _registry_lines()[:]
    gauges: dict[str, tuple[str, Any]] = {
        "questioncraft_drift_share": (
            "Share of monitored features flagged as drifted",
            drift.LATEST.get("drift_share"),
        ),
        "questioncraft_drift_domain_auc": (
            "Classifier two-sample test ROC-AUC",
            drift.LATEST.get("domain_auc"),
        ),
        "questioncraft_drift_detected": (
            "1 if the last drift run raised an alarm",
            drift.LATEST.get("drift_detected"),
        ),
        "questioncraft_window_accuracy": (
            "Accuracy on the last labelled monitoring window",
            drift.LATEST.get("window_accuracy"),
        ),
    }
    for name, (help_, val) in gauges.items():
        if val is None:
            continue
        out += [f"# HELP {name} {help_}", f"# TYPE {name} gauge", f"{name} {float(val):.4f}"]
    return out


def dashboard_response():
    return FileResponse(STATIC / "dashboard.html", media_type="text/html")
