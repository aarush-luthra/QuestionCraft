"""
tests/test_phase3.py
====================
Phase 3: drift detection, model versioning + gates, paper generation, governance, API.

Runs against an isolated MLflow database and state folder (see the ``phase3_env`` fixture),
so the repository's registry and reports are never touched.
"""

from __future__ import annotations

import itertools
import json
import os

import pytest

PW = "test-only-password-1"
TEST_USERS = {"coord": "course-coordinator", "eng": "ml-engineer", "setter": "question-setter"}


@pytest.fixture(scope="session")
def phase3_env(tmp_path_factory):
    d = tmp_path_factory.mktemp("phase3")
    os.environ["QC_PHASE3_STATE_DIR"] = str(d)
    os.environ["QC_PHASE3_MLFLOW_URI"] = "sqlite:///" + (d / "mlflow.db").as_posix()
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    os.environ["QC_PHASE3_USERS_FILE"] = str(d / "users.yaml")
    from src.phase3 import auth, versioning

    # Test users only; real users live in configs/phase3_users.yaml (git-ignored).
    auth.save_users(
        {
            name: {"role": role, "name": name.title(), "password_hash": auth.hash_password(PW)}
            for name, role in TEST_USERS.items()
        }
    )

    versioning._MODEL_CACHE.clear()
    versioning.bootstrap()
    yield d
    for k in ("QC_PHASE3_STATE_DIR", "QC_PHASE3_MLFLOW_URI", "QC_PHASE3_USERS_FILE"):
        os.environ.pop(k, None)


# ── Pure units (no registry) ──────────────────────────────────────────────────


def test_blueprints_render_unique_ids():
    from src.phase3.blueprints import render_all

    cands = render_all()
    ids = [c["id"] for c in cands]
    assert len(ids) == len(set(ids))
    assert all("{" not in c["question"] for c in cands), "unfilled template slot"
    assert {c["unit"] for c in cands} == {1, 2, 3, 4, 5}


def test_past_paper_corpus_loads():
    from src.phase3.corpus import labelled_pool, mlops_past_questions

    assert len(mlops_past_questions()) == 118
    assert len(labelled_pool()) > 250


def test_psi_is_zero_for_identical_and_large_for_shifted():
    import numpy as np

    from src.phase3.drift import psi

    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 500)
    assert psi(a, a) < 0.01
    assert psi(a, a + 2) > 0.5


def test_ocr_corruption_changes_characters():
    import random

    from src.phase3.drift import _ocr_corrupt

    text = "Explain the role of a model registry in a deployment pipeline."
    out = _ocr_corrupt(text, random.Random(1))
    assert out != text


# ── Registry-backed behaviour ─────────────────────────────────────────────────


def test_audit_chain_detects_tampering(phase3_env):
    from src.phase3 import audit

    audit.record("test.event", "tester", {"n": 1})
    audit.record("test.event", "tester", {"n": 2})
    assert audit.verify()["valid"]

    path = phase3_env / "audit_log.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    original = path.read_text(encoding="utf-8")
    entry = json.loads(lines[-2])
    entry["details"]["n"] = 999
    lines[-2] = json.dumps(entry)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    v = audit.verify()
    assert not v["valid"]
    path.write_text(original, encoding="utf-8")
    assert audit.verify()["valid"]


def test_audit_anchor_catches_a_fully_rewritten_log(phase3_env):
    """Recomputing every hash makes the chain look valid; the MLflow anchor still catches it."""
    from src.phase3 import audit

    audit.record("test.event", "tester", {"n": 1})
    audit.record("test.event", "tester", {"n": 2})
    path = phase3_env / "audit_log.jsonl"
    original = path.read_text(encoding="utf-8")
    assert audit.verify()["anchor"]["seq"] == len(original.splitlines())

    # Rewrite history and recompute the whole chain.
    entries = [json.loads(x) for x in original.splitlines()]
    entries[-1]["details"]["n"] = 999
    prev = audit.GENESIS
    for e in entries:
        e["prev_hash"] = prev
        e["hash"] = audit._digest(e)
        prev = e["hash"]
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    v = audit.verify()
    assert not v["valid"] and "rewritten" in v["reason"]

    # Truncation is caught too.
    path.write_text("".join(x + "\n" for x in original.splitlines()[:-1]), encoding="utf-8")
    v = audit.verify()
    assert not v["valid"] and "deleted" in v["reason"]

    path.write_text(original, encoding="utf-8")
    assert audit.verify()["valid"]


def test_clean_traffic_is_stable(phase3_env):
    from src.phase3 import drift

    r = drift.run("none", 0.0, seed=42)
    assert r["status"] == "stable"
    assert r["recommendation"]["action"] == "none"


@pytest.mark.parametrize(
    "mode,action",
    [("ocr_noise", "fix_pipeline"), ("domain", "block_input"), ("scenario", "retrain")],
)
def test_injected_drift_is_detected_with_the_right_action(phase3_env, mode, action):
    from src.phase3 import drift

    r = drift.run(mode, 0.6, seed=42)
    assert r["status"] == "drift"
    assert r["recommendation"]["action"] == action


def test_versioning_promotes_better_model_and_refuses_noisy_labels(phase3_env):
    from src.phase3 import versioning

    v1 = versioning.version_in("Production")["version"]
    good = versioning.train_version("verb-features", triggered_by="test")
    assert versioning.list_versions()[0]["stage"] == "Staging"
    res = versioning.promote(good["version"])
    assert res["promoted"], res
    stages = {v["version"]: v["stage"] for v in versioning.list_versions()}
    assert stages[good["version"]] == "Production" and stages[v1] == "Archived"

    bad = versioning.train_version("unreviewed-labels", triggered_by="test")
    res = versioning.promote(bad["version"])
    assert not res["promoted"]
    assert any(not c["passed"] for c in res["checks"])

    rb = versioning.rollback()
    assert rb["rolled_back"] and rb["to"] == v1


def test_generated_paper_is_new_and_passes_checks(phase3_env):
    from src.phase3 import governance, paper
    from src.phase3.corpus import load_config, mlops_past_questions

    p = paper.assemble("CIE-2", seed=7)
    cfg = load_config()["paper"]
    assert p["analytics"]["total_marks"] == 50
    assert [q["no"] for q in p["questions"]] == [
        "1a",
        "1b",
        "2a",
        "2b",
        "3a",
        "3b",
        "4a",
        "4b",
        "5",
    ]
    past = {q["question"].strip().lower() for q in mlops_past_questions()}
    assert not any(q["question"].strip().lower() in past for q in p["questions"])
    assert p["analytics"]["max_past_similarity"] < cfg["novelty_threshold"]
    assert p["analytics"]["rejected_as_too_similar"] > 0, "novelty filter should reject staples"

    checks = {c["check"]: c for c in governance.paper_checks(p)}
    assert not checks["Human approval"]["passed"]
    blocking = [
        c for n, c in checks.items() if c["blocking"] and not c["passed"] and n != "Human approval"
    ]
    assert not blocking, blocking

    out = paper.approve(p["paper_id"], "course-coordinator", "approve", "ok")
    assert out["approved"] and out["paper"]["status"] == "approved"


@pytest.mark.parametrize("exam,part_a_count", [("SEE", 11)])
def test_see_paper_matches_the_real_layout(phase3_env, exam, part_a_count):
    from src.phase3 import governance, paper
    from src.phase3.corpus import load_config, mlops_past_questions
    from src.phase3.render import paper_pdf

    fmt = load_config()["see"]["formats"][exam]
    p = paper.assemble(exam, seed=3, session="February/ March 2027")
    qs = p["questions"]
    part_a = [q for q in qs if q["part"] == "A"]
    assert len(part_a) == part_a_count and sum(q["marks"] for q in part_a) == 20
    assert [q["marks"] for q in part_a] == fmt["part_a"]
    for spec in fmt["part_b"]:
        sub = [q for q in qs if q.get("main") == spec["num"]]
        assert [q["marks"] for q in sub] == spec["marks"]
        assert {q["unit"] for q in sub} == {spec["unit"]}
    assert p["analytics"]["total_marks"] == 100
    assert len({q["family"] for q in qs}) == len(qs), "a topic is asked twice"
    past = {q["question"].strip().lower() for q in mlops_past_questions()}
    assert not any(q["question"].strip().lower() in past for q in qs)
    assert p["header"]["paper_ref"].startswith("QC-")
    assert "February/ March 2027" in p["header"]["exam_line"]
    blocking = [c for c in governance.paper_checks(p) if c["blocking"] and not c["passed"]]
    assert [c["check"] for c in blocking] == ["Human approval"]
    pdf = paper_pdf(p, governance.paper_checks(p))
    assert pdf[:4] == b"%PDF"


def test_paper_pdf_renders(phase3_env):
    from src.phase3 import governance, paper
    from src.phase3.render import paper_pdf

    p = paper.assemble("CIE-1", seed=3)
    pdf = paper_pdf(p, governance.paper_checks(p))
    assert pdf[:4] == b"%PDF" and len(pdf) > 2000


def test_phase2_registry_import_is_exact_and_idempotent(phase3_env):
    import json

    from src.phase3 import versioning
    from src.registry.model_manager import REGISTRY_MODELS, ModelRegistryManager
    from src.registry.phase2_import import EXPORT, import_registry

    uri = versioning.tracking_uri()
    first = import_registry(uri)
    assert set(first["models"].values()) == {"restored v1-v2"}
    assert set(import_registry(uri)["models"].values()) == {"already present"}

    export = json.loads(EXPORT.read_text(encoding="utf-8"))["models"]
    mgr = ModelRegistryManager(uri)
    for key, name in REGISTRY_MODELS.items():
        vs = {int(v.version): v for v in mgr.client.search_model_versions(f"name='{name}'")}
        assert {k: v.current_stage for k, v in vs.items()} == {1: "Production", 2: "Staging"}
        for ev in export[key]["all_versions"]:
            metrics, _ = mgr.get_run_metrics_params(key, str(ev["version"]))
            assert metrics["test_accuracy"] == ev["metrics"]["test_accuracy"]
            assert vs[ev["version"]].tags["phase2_run_id"] == ev["run_id"]
        assert str(mgr.client.get_registered_model(name).aliases["phase2"]) == "2"
        assert mgr.evaluate_promotion(key)["all_passed"]
    # Phase 3 model untouched
    assert versioning.version_in("Production") is not None


def test_phase3_api(phase3_env, monkeypatch):
    monkeypatch.setenv("QC_PHASE3_BOOTSTRAP", "0")
    from fastapi.testclient import TestClient

    from src.serving.app import app

    with TestClient(app) as client:
        assert client.get("/dashboard").status_code == 200
        ov = client.get("/phase3/overview").json()
        assert len(ov["stages"]) == 10
        r = client.post("/phase3/classify", json={"question_text": "Define model drift."})
        assert r.status_code == 200 and r.json()["bloom_level"].startswith("L")
        r = client.post(
            "/phase3/drift/run", json={"mode": "ocr_noise", "severity": 0.6, "seed": 42}
        )
        assert r.status_code == 200 and r.json()["status"] == "drift"
        assert "questioncraft_drift_share" in client.get("/metrics").text
        assert client.post("/phase3/drift/run", json={"mode": "bogus"}).status_code == 400
        assert client.get("/phase3/governance").json()["audit"]["verify"]["valid"]
        p2 = client.get("/phase3/phase2").json()
        assert p2["registered"] == 3 and p2["proof"]["cicd"]["tests"]["tests_passed"] == 53


def test_promote_and_approve_need_the_right_role(phase3_env, monkeypatch):
    monkeypatch.setenv("QC_PHASE3_BOOTSTRAP", "0")
    from fastapi.testclient import TestClient

    from src.phase3 import audit, paper, versioning
    from src.serving.app import app

    prod = versioning.version_in("Production")["version"]
    draft = paper.assemble("CIE-1", seed=5)["paper_id"]
    with TestClient(app) as c:
        # Not signed in
        assert c.post(f"/phase3/versions/{prod}/promote").status_code == 401
        assert (
            c.post(f"/phase3/papers/{draft}/review", json={"decision": "approve"}).status_code
            == 401
        )
        # Wrong password
        assert (
            c.post("/phase3/auth/login", json={"username": "coord", "password": "nope"}).status_code
            == 401
        )
        # Wrong role
        assert (
            c.post("/phase3/auth/login", json={"username": "setter", "password": PW}).status_code
            == 200
        )
        r = c.post(f"/phase3/versions/{prod}/promote")
        assert r.status_code == 403 and "Course coordinator" in r.json()["detail"]
        assert (
            c.post(f"/phase3/papers/{draft}/review", json={"decision": "approve"}).status_code
            == 403
        )
        # Cross-site request with a valid cookie is refused
        c.post("/phase3/auth/login", json={"username": "coord", "password": PW})
        bad = c.post(f"/phase3/versions/{prod}/promote", headers={"origin": "http://evil.example"})
        assert bad.status_code == 403
        # Right role
        me = c.get("/phase3/auth/me").json()
        assert me["role"] == "course-coordinator" and "model.promote" in me["permissions"]
        assert c.post(f"/phase3/versions/{prod}/promote").json()["promoted"]
        r = c.post(f"/phase3/papers/{draft}/review", json={"decision": "approve", "note": "ok"})
        assert r.status_code == 200 and r.json()["paper"]["approval"]["by"] == "Coord"
        # The audit log names the signed-in user, not a typed-in role
        last = [e for e in audit.read_all() if e["event"] == "paper.approved"][-1]
        assert last["actor"] == "coord" and last["role"] == "course-coordinator"
        # Sign out ends the session
        c.post("/phase3/auth/logout")
        assert c.post(f"/phase3/versions/{prod}/promote").status_code == 401
    assert audit.verify()["valid"]


def test_tampered_session_token_is_rejected(phase3_env):
    from src.phase3 import auth

    token = auth.issue_token({"username": "setter", "role": "question-setter", "name": "Setter"})
    payload, sig = token.rsplit(".", 1)
    forged = auth._b64(auth._unb64(payload).replace(b"question-setter", b"course-coordinator"))
    assert auth.read_token(f"{forged}.{sig}") is None
    assert auth.read_token(token)["role"] == "question-setter"


@pytest.mark.parametrize("mode", ["temporal", "label_shift"])
def test_temporal_and_label_shift_drift_modes(phase3_env, mode):
    from src.phase3 import drift

    r = drift.run(mode, 0.7, seed=42)
    assert r["status"] in ("warning", "drift")
    assert any(r["signals"].values())
    assert r["recommendation"]["action"] != "none"


def test_drift_severity_increases_psi(phase3_env):
    from src.phase3 import drift

    low = drift.run("scenario", 0.1, seed=42)
    high = drift.run("scenario", 0.8, seed=42)
    max_psi_low = max(f["psi"] for f in low["features"])
    max_psi_high = max(f["psi"] for f in high["features"])
    assert max_psi_high > max_psi_low
    assert high["drift_share"] >= low["drift_share"]


def test_model_artifact_tamper_detection(phase3_env):
    from src.phase3 import audit, versioning

    prod = versioning.version_in("Production")
    assert prod is not None
    pkl = versioning._artifact_dir(prod["version"]) / "model.pkl"
    original = pkl.read_bytes()
    try:
        pkl.write_bytes(original + b"\x00CORRUPT")
        versioning._MODEL_CACHE.clear()
        with pytest.raises(RuntimeError, match="integrity check failed"):
            versioning.load_version(prod["version"])
        events = audit.read_all()
        assert any(e["event"] == "model.integrity_failure" for e in events)
    finally:
        pkl.write_bytes(original)
        versioning._MODEL_CACHE.clear()


def test_live_buffer_drift_detection(phase3_env):
    from src.phase3 import drift

    saved = list(drift.LIVE_BUFFER)
    drift.LIVE_BUFFER.clear()
    try:
        with pytest.raises(ValueError, match="Window too small"):
            drift.run("live", 1.0, seed=42)

        sample_questions = [
            "Explain the role of a model registry in MLOps pipelines.",
            "Compare feature stores and data warehouses for ML serving.",
            "Design a canary rollout strategy for a classification API.",
            "Analyze how concept drift differs from covariate shift.",
            "Evaluate Prometheus metrics for monitoring inference latency.",
            "Describe how DVC versions datasets alongside git commits.",
            "Summarize the differences between L1 and L6 Bloom levels.",
            "Calculate the population stability index for two distributions.",
            "Justify why human approval is needed before releasing exam papers.",
            "Implement a reproducible train-test split without data leakage.",
            "Discuss tamper-evident hash chaining in governance audit logs.",
            "Propose an alerting threshold for out-of-vocabulary rate spikes.",
        ]
        drift.LIVE_BUFFER.extend(sample_questions)
        res = drift.run("live", 1.0, seed=42)
        assert res["mode"] == "live"
        assert res["window_rows"] == 12
        assert len(res["features"]) > 0
        assert "prediction" in res
    finally:
        drift.LIVE_BUFFER.clear()
        drift.LIVE_BUFFER.extend(saved)


def test_paper_novelty_flags_exact_past_question_and_model_card(phase3_env):
    from src.phase3 import paper, versioning
    from src.phase3.corpus import mlops_past_questions

    past_q = mlops_past_questions()[0]
    candidate = {
        "id": "test-exact-past",
        "blueprint": "test-bp",
        "question": past_q["question"],
        "marks": 4,
        "bt": 2,
        "co": "CO1",
        "unit": 1,
        "topic": "test",
        "domain": "",
        "scenario": False,
    }
    scored, _ = paper._score([candidate])
    assert scored[0]["novelty"]["max_similarity"] >= 0.99

    prod = versioning.version_in("Production")
    card = versioning.model_card(prod["version"])
    assert card is not None
    for key in (
        "intended_use",
        "out_of_scope",
        "training_data",
        "evaluation",
        "limitations",
        "owners",
    ):
        assert key in card


# ── Service links ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "env, mlflow_port, grafana_port",
    [({}, 5000, 3000), ({"MLFLOW_HOST_PORT": "5001", "GRAFANA_HOST_PORT": "3001"}, 5001, 3001)],
)
def test_service_links_follow_configured_ports(
    monkeypatch, tmp_path, env, mlflow_port, grafana_port
):
    import sys

    from src.serving import phase3_routes

    for key in ("MLFLOW_HOST_PORT", "GRAFANA_HOST_PORT"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    probed = []
    monkeypatch.setattr(phase3_routes, "_port_open", lambda p: probed.append(p) or False)
    links = {s["name"]: s for s in phase3_routes.services()}
    assert links["MLflow UI"]["url"] == f"http://localhost:{mlflow_port}"
    assert links["Grafana"]["url"].startswith(f"http://localhost:{grafana_port}/d/")
    assert {mlflow_port, grafana_port} <= set(probed)

    # The local launcher must start the services on the same ports the dashboard links to.
    monkeypatch.syspath_prepend("scripts")
    sys.modules.pop("monitoring_stack", None)
    import monitoring_stack

    assert monitoring_stack.cmd_mlflow()[0][-1] == str(mlflow_port)
    monkeypatch.setattr(monitoring_stack, "_find", lambda *_: monitoring_stack.ROOT / "grafana")
    monkeypatch.setattr(monitoring_stack, "TOOLS", tmp_path)
    assert monitoring_stack.cmd_grafana()[1]["GF_SERVER_HTTP_PORT"] == str(grafana_port)


# ── No repeats across approved papers · course-outcome balance ────────────────


@pytest.fixture
def empty_paper_store(phase3_env, tmp_path, monkeypatch):
    """Papers saved by a test are invisible to every other test."""
    from src.phase3 import paper

    monkeypatch.setattr(paper, "_dir", lambda: tmp_path)
    return paper


def _blueprints(p):
    return {q["blueprint"] for q in p["questions"]}


def _approve(paper, p):
    assert paper.approve(p["paper_id"], "course-coordinator", "approve")["approved"]


@pytest.mark.parametrize("exam", ["CIE-2", "SEE"])
def test_new_paper_avoids_questions_from_approved_papers(empty_paper_store, exam):
    paper = empty_paper_store
    first = paper.assemble(exam, seed=7)
    _approve(paper, first)

    second = paper.assemble(exam, seed=7)

    assert not _blueprints(first) & _blueprints(second)
    assert second["provenance"]["avoided_papers"] == [first["paper_id"]]
    assert second["analytics"]["repeated_from_approved"] == []


def test_drafts_and_rejected_papers_do_not_block_questions(empty_paper_store):
    paper = empty_paper_store
    draft = paper.assemble("CIE-2", seed=7)
    rejected = paper.assemble("CIE-2", seed=7)
    paper.approve(rejected["paper_id"], "course-coordinator", "reject")

    again = paper.assemble("CIE-2", seed=7)

    assert _blueprints(again) == _blueprints(draft)
    assert again["provenance"]["avoided_papers"] == []


def test_paper_regenerates_exactly_after_later_approvals(empty_paper_store):
    paper = empty_paper_store
    original = paper.assemble("CIE-2", seed=11)
    _approve(paper, original)

    redo = paper.assemble("CIE-2", seed=11, avoid=original["provenance"]["avoided_papers"])

    assert [q["question"] for q in redo["questions"]] == [
        q["question"] for q in original["questions"]
    ]


def test_repeats_are_allowed_but_reported_when_supply_runs_out(empty_paper_store):
    from src.phase3 import governance
    from src.phase3.blueprints import render_all

    paper = empty_paper_store
    used = paper.assemble("CIE-2", seed=7)
    # Pretend an approved paper has already used every blueprint.
    every = sorted({c["blueprint"] for c in render_all()})
    used["questions"] = [{**used["questions"][0], "blueprint": b} for b in every]
    used["status"] = "approved"
    paper.save(used)

    p = paper.assemble("CIE-2", seed=8)

    assert p["analytics"]["repeated_from_approved"] == [q["no"] for q in p["questions"]]
    check = {c["check"]: c for c in governance.paper_checks(p)}["Repeats from approved papers"]
    assert not check["passed"] and not check["blocking"]


UNIT_CHOICES = [list(c) for n in range(1, 6) for c in itertools.combinations([1, 2, 3, 4, 5], n)]


@pytest.mark.parametrize("units", UNIT_CHOICES, ids=lambda u: "units" + "".join(map(str, u)))
def test_cie_marks_are_balanced_across_course_outcomes(empty_paper_store, units):
    share = 50 / len(units)
    for seed in (1, 93053):
        marks = empty_paper_store.assemble("CIE-2", seed=seed, units=units)["analytics"][
            "marks_by_co"
        ]
        assert set(marks) == {f"CO{u}" for u in units}
        assert all(abs(m - share) <= 4 for m in marks.values()), marks


# ── Fairness (GOV-09) and policy sources ─────────────────────────────────────


@pytest.mark.parametrize("seed", [1, 42, 77])
def test_see_or_choices_are_equally_demanding(phase3_env, seed):
    from src.phase3 import governance, paper
    from src.phase3.corpus import load_config

    max_gap = load_config()["fairness"]["max_or_bt_gap"]
    p = paper.assemble("SEE", seed=seed)

    def mean_bt(m):
        sub = [q for q in p["questions"] if q.get("main") == m]
        return sum(q["bt"] * q["marks"] for q in sub) / sum(q["marks"] for q in sub)

    for a, b in p["layout"]["or_pairs"]:
        assert abs(mean_bt(a) - mean_bt(b)) <= max_gap + 1e-9, (a, b)
    check = {c["check"]: c for c in governance.paper_checks(p)}["OR choices equally demanding"]
    assert check["passed"] and check["blocking"]


def test_or_parity_check_catches_an_unequal_pair(phase3_env):
    from src.phase3 import governance, paper

    p = paper.assemble("SEE", seed=5)
    for q in p["questions"]:
        if q.get("main") == 3:
            q["bt"] = 1
        elif q.get("main") == 4:
            q["bt"] = 5
    check = {c["check"]: c for c in governance.paper_checks(p)}["OR choices equally demanding"]
    assert not check["passed"]


def test_fairness_report_compares_question_groups(phase3_env):
    from src.phase3 import governance

    r = governance.fairness_report()
    assert r["version"] is not None
    names = {g["grouping"] for g in r["groups"]}
    assert names == {"Question length", "Exam type", "Paper batch"}
    for g in r["groups"]:
        accs = [x["accuracy"] for x in g["groups"]]
        assert all(0 <= a <= 1 for a in accs)
        assert g["passed"] == (g["gap"] <= r["max_gap"])


def test_every_policy_cites_a_source(phase3_env):
    from src.phase3 import governance

    ov = governance.overview()
    assert {p["id"] for p in ov["policies"]} >= {"GOV-09"}
    for p in ov["policies"]:
        assert p["sources"], p["id"]
        for s in p["sources"]:
            assert s["doc"] and s["clause"]
            assert s["url"] is None or s["url"].startswith("https://")
    assert ov["risk_tier"]["source"]["clause"] == "Annex III, point 3(b)"
    assert len(ov["template"]) == 8


def test_overview_lists_phase_1_to_3(phase3_env):
    from fastapi.testclient import TestClient

    from src.serving.app import app

    o = TestClient(app).get("/phase3/overview").json()
    assert [p["phase"] for p in o["phases"]] == ["Phase 1", "Phase 2", "Phase 3"]
    assert all(s["name"] and s["metric"] for p in o["phases"] for s in p["steps"])


# ── Release evidence: drift-reviewed recipe, canary, post-release check ───────


def test_drift_reviewed_recipe_trains_on_drifted_questions_but_never_golden(phase3_env):
    from src.phase3 import drift, versioning
    from src.phase3.bloom_model import golden_split, recipe_data, reviewed_drift_rows
    from src.phase3.corpus import data_hash

    drift.run("scenario", 0.6, seed=42)  # recommends retrain, so it queues its rows
    queued = reviewed_drift_rows()
    golden_ids = {r["id"] for r in golden_split()[1]}
    assert queued and not any(r["id"].split("~")[0] in golden_ids for r in queued)
    base, plus = recipe_data("full_pool", 42), recipe_data("full_pool_plus_drift", 42)
    assert len(plus) == len(base) + len(queued)
    assert data_hash(plus) != data_hash(base)

    v = versioning.train_version("drift-reviewed", triggered_by="test")
    old = versioning.train_version("drift-retrain", triggered_by="test")
    assert v["tags"]["data_hash"] != old["tags"]["data_hash"]
    assert v["metrics"]["train_rows"] > old["metrics"]["train_rows"]


def test_canary_splits_traffic_and_compares_versions(phase3_env):
    from fastapi.testclient import TestClient

    from src.phase3 import release, versioning
    from src.serving.app import app

    staging = next(v for v in versioning.list_versions() if v["stage"] == "Staging")
    client = TestClient(app)
    r = client.post("/phase3/canary/start", json={"version": staging["version"], "ratio": 0.2})
    assert r.status_code == 401  # releasing traffic needs a coordinator or HoD

    release.start_canary(staging["version"], 0.5)
    served = {
        client.post("/phase3/classify", json={"question_text": f"Explain drift {i}"}).json()[
            "served_by"
        ]
        for i in range(30)
    }
    assert served == {"canary", "production"}

    ev = release.evaluate_canary()
    assert ev["canary_version"] == staging["version"]
    assert ev["split"]["canary"]["n"] + ev["split"]["production"]["n"] == ev["traffic"]["n"]
    assert ev["verdict"] in ("promote", "stop")
    assert ev["verdict"] == "stop" or ev["accuracy_delta"] >= -0.03
    assert not release.stop_canary()["active"]


def test_release_check_compares_new_production_with_the_one_it_replaced(phase3_env):
    from src.phase3 import release, versioning

    before = versioning.version_in("Production")["version"]
    cand = versioning.train_version("drift-reviewed", triggered_by="test")
    assert versioning.promote(cand["version"])["promoted"]

    r = release.release_check()
    assert (r["production"], r["previous"]) == (cand["version"], before)
    worse = (
        r["accuracy_drop"] > r["limits"]["max_accuracy_drop"]
        or r["f1_drop"] > r["limits"]["max_f1_drop"]
    )
    assert r["verdict"] == ("rollback" if worse else "keep")
    assert sum(r["flips"].values()) == r["changed_predictions"]

    assert versioning.rollback()["to"] == before
