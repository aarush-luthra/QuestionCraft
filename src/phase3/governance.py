"""
src/phase3/governance.py
========================
Governance for QuestionCraft. The use case evaluates learning outcomes, so it is treated
as high-risk (the EU AI Act lists education-assessment systems as high-risk in Annex III).
The controls below match that risk level:

  Accountability   RACI with a named human approver for models and for papers
  Traceability     hash-chained audit trail, model cards, data fingerprints, lineage
  Model control    promotion gates, Staging/Production/Archived lifecycle, rollback
  Output control   policy checks on every paper and mandatory human sign-off
  Privacy          question text only; no student data enters the pipeline
  Monitoring       drift alarms are audited and mapped to an action, not auto-retrained
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.phase3 import audit, versioning
from src.phase3.corpus import load_config

RACI = [
    {
        "activity": "Curate past-paper corpus and BT labels",
        "R": "Exam cell",
        "A": "HoD",
        "C": "Course faculty",
        "I": "ML engineer",
    },
    {
        "activity": "Train and register a model version",
        "R": "ML engineer",
        "A": "ML lead",
        "C": "Course coordinator",
        "I": "HoD",
    },
    {
        "activity": "Promote a version to Production",
        "R": "ML engineer",
        "A": "Course coordinator",
        "C": "ML lead",
        "I": "Exam cell",
    },
    {
        "activity": "Respond to a drift alarm",
        "R": "ML engineer",
        "A": "ML lead",
        "C": "Course coordinator",
        "I": "HoD",
    },
    {
        "activity": "Generate a CIE paper draft",
        "R": "Question setter",
        "A": "Course coordinator",
        "C": "ML engineer",
        "I": "Exam cell",
    },
    {
        "activity": "Approve and release a paper",
        "R": "Course coordinator",
        "A": "HoD",
        "C": "Question setter",
        "I": "Exam cell",
    },
]

POLICIES = [
    {
        "id": "GOV-01",
        "name": "Human approval before release",
        "why": "A generated paper is a draft. Only a course coordinator can release it, and the decision is logged.",
    },
    {
        "id": "GOV-02",
        "name": "Gated promotion",
        "why": "A model version reaches Production only if it beats the floors and does not regress against the current Production version on the same golden set.",
    },
    {
        "id": "GOV-03",
        "name": "Academic integrity",
        "why": "No released question may sit within the novelty threshold of any past AI254TA question.",
    },
    {
        "id": "GOV-04",
        "name": "Outcome coverage",
        "why": "Course outcomes assigned to a CIE test share its marks about equally, with at least half the marks at Apply level or above.",
    },
    {
        "id": "GOV-05",
        "name": "Traceability",
        "why": "Every paper records its seed, model version, blueprint hash and avoided papers, so it can be regenerated exactly.",
    },
    {
        "id": "GOV-06",
        "name": "Tamper-evident audit trail",
        "why": "Each governance event is chained to the previous one with SHA-256, so edits to history are detectable.",
    },
    {
        "id": "GOV-07",
        "name": "Drift response is a decision, not a reflex",
        "why": "Alarms map to an action (retrain, fix the pipeline, block input). Retraining on corrupted or out-of-scope data is not allowed.",
    },
    {
        "id": "GOV-08",
        "name": "Data minimisation",
        "why": "Only question text and paper metadata are processed. No student or faculty personal data is stored.",
    },
]

_PII = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b[6-9]\d{9}\b|\b1RV\d{2}[A-Z]{2}\d{3}\b", re.I)


def paper_checks(paper: dict[str, Any], ignore_approval: bool = False) -> list[dict[str, Any]]:
    full = load_config()
    cfg = full["paper"]
    is_see = paper.get("format", "cie").startswith("see")
    qs = paper["questions"]
    a = paper["analytics"]
    texts = [q["question"] for q in qs]
    sims = cosine_similarity(TfidfVectorizer(stop_words="english").fit_transform(texts))
    np.fill_diagonal(sims, 0)
    prod_versions = {v["version"]: v for v in versioning.list_versions()}
    mv = paper["provenance"]["model_version"]
    mver = prod_versions.get(mv)
    from src.phase3.paper import exam_cos

    if is_see:
        cos, max_marks = [f"CO{u}" for u in range(1, 6)], 100
        min_ho = full["see"]["min_higher_order_part_b"]
        ho_label = "Part B marks at BT 3 or above"
    else:
        units = (
            paper["provenance"].get("units") or cfg["exams"][paper["provenance"]["exam"]]["units"]
        )
        cos, max_marks = exam_cos({"units": units}), cfg["max_marks"]
        min_ho, ho_label = cfg["min_higher_order_marks"], "marks at BT 3 or above"
    missing_cos = sorted(set(cos) - set(a["marks_by_co"]))

    checks = [
        (
            "Total marks",
            a["total_marks"] == max_marks,
            True,
            f"{a['total_marks']} / {max_marks}"
            + (f" answerable ({a.get('printed_marks')} printed with OR choices)" if is_see else ""),
        ),
        (
            "Course-outcome coverage",
            not missing_cos,
            True,
            "All of " + ", ".join(cos) if not missing_cos else "Missing " + ", ".join(missing_cos),
        ),
        (
            "Bloom's balance",
            a["higher_order_marks"] >= min_ho,
            True,
            f"{a['higher_order_marks']} {ho_label} (min {min_ho})",
        ),
        (
            "Novelty against past papers",
            a["max_past_similarity"] < cfg["novelty_threshold"],
            True,
            f"Closest past match {a['max_past_similarity']:.2f} (limit {cfg['novelty_threshold']:.2f})",
        ),
        (
            "No duplicates inside the paper",
            float(sims.max()) < cfg["intra_paper_threshold"],
            True,
            f"Highest pairwise similarity {float(sims.max()):.2f}",
        ),
        (
            "Repeats from approved papers",
            not a.get("repeated_from_approved"),
            False,
            (
                "No question reused from an approved paper"
                if not a.get("repeated_from_approved")
                else "Reused in " + ", ".join(a["repeated_from_approved"])
            ),
        ),
        (
            "Bloom's level verified by model",
            not a["needs_review"],
            False,
            (
                "Model agrees within one level on every question"
                if not a["needs_review"]
                else "Reviewer to confirm " + ", ".join(a["needs_review"])
            ),
        ),
        (
            "Generated by a gated model version",
            bool(mver) and mver["stage"] in ("Production", "Archived"),
            True,
            f"v{mv} ({mver['stage']})" if mver else "Model version not found in registry",
        ),
        (
            "Reproducible",
            all(
                paper["provenance"].get(k) is not None
                for k in ("seed", "model_version", "blueprint_hash")
            ),
            True,
            f"seed {paper['provenance']['seed']} · blueprints {paper['provenance']['blueprint_hash'][:8]}",
        ),
        ("No personal data", not any(_PII.search(t) for t in texts), True, "Question text only"),
    ]
    if is_see:
        checks += _see_structure_checks(paper)
    if not ignore_approval:
        appr = paper.get("approval") or {}
        checks.append(
            (
                "Human approval",
                paper["status"] == "approved",
                True,
                (
                    f"{paper['status'].title()} by {appr.get('role', 'course coordinator')}"
                    if appr
                    else "Awaiting course coordinator"
                ),
            )
        )
    return [{"check": n, "passed": bool(p), "blocking": b, "evidence": e} for n, p, b, e in checks]


def _see_structure_checks(paper: dict[str, Any]) -> list[tuple]:
    """Layout rules printed on every RVCE SEE paper."""
    qs, layout = paper["questions"], paper["layout"]
    part_a = sum(q["marks"] for q in qs if q.get("part") == "A")
    per_main: dict[int, int] = {}
    unit_of: dict[int, set] = {}
    for q in qs:
        if q.get("part") == "B":
            per_main[q["main"]] = per_main.get(q["main"], 0) + q["marks"]
            unit_of.setdefault(q["main"], set()).add(q["unit"])
    bad_mains = [m for m, v in per_main.items() if v != 16]
    pairs_ok = all(unit_of.get(a, set()) == unit_of.get(b, set()) for a, b in layout["or_pairs"])
    families = [q.get("family") or q["blueprint"] for q in qs]
    return [
        (
            "Part A = 20 marks",
            part_a == 20,
            True,
            f"{len(layout['part_a'])} questions, {part_a} marks",
        ),
        (
            "Every Part B question = 16 marks",
            not bad_mains,
            True,
            "Q2-Q10 at 16 each" if not bad_mains else "Off: " + ", ".join(map(str, bad_mains)),
        ),
        (
            "OR pairs test the same unit",
            pairs_ok,
            True,
            " · ".join(
                f"Q{a}/Q{b}: unit {min(unit_of.get(a, {0}))}" for a, b in layout["or_pairs"]
            ),
        ),
        (
            "No topic asked twice",
            len(families) == len(set(families)),
            True,
            f"{len(set(families))} distinct topics across {len(qs)} questions",
        ),
    ]


def model_checks() -> dict[str, Any]:
    prod = versioning.version_in("Production")
    if not prod:
        return {"production": None, "checks": []}
    gates = versioning.evaluate_gates(prod["version"])
    card = versioning.model_card(prod["version"])
    checks = [
        {
            "check": "Promotion gates",
            "passed": gates["passed"],
            "evidence": f"{sum(c['passed'] for c in gates['checks'])}/{len(gates['checks'])} passed",
        },
        {
            "check": "Model card published",
            "passed": card is not None,
            "evidence": f"model_cards/v{prod['version']}.json",
        },
        {
            "check": "Training-data fingerprint",
            "passed": bool(prod["tags"].get("data_hash")),
            "evidence": prod["tags"].get("data_hash", "")[:12],
        },
        {
            "check": "Reason for version recorded",
            "passed": bool(prod["tags"].get("reason")),
            "evidence": prod["tags"].get("reason", ""),
        },
        {
            "check": "Artifact integrity (SHA-256)",
            "passed": _artifact_ok(prod),
            "evidence": prod["tags"].get("artifact_sha256", "not recorded")[:12],
        },
        {
            "check": "Lineage recorded",
            "passed": "parent_version" in prod["tags"],
            "evidence": "parent v" + prod["tags"].get("parent_version", "?"),
        },
    ]
    return {"production": prod["version"], "checks": checks, "model_card": card}


def _safe(fn, default):
    try:
        return fn()
    except Exception:  # pragma: no cover - governance view must render without Phase 2
        return default


def _artifact_ok(v: dict) -> bool:
    expected = v["tags"].get("artifact_sha256")
    local = versioning._artifact_dir(v["version"])
    if not expected or local is None or not (local / "model.pkl").exists():
        return False
    return versioning._sha256(local / "model.pkl") == expected


def phase2_model_checks() -> list[dict[str, Any]]:
    """Governance view of the three Phase 2 models in the shared registry."""
    from src.registry.model_manager import REGISTRY_MODELS, ModelRegistryManager

    mgr = ModelRegistryManager(versioning.tracking_uri())
    out = []
    for key, name in REGISTRY_MODELS.items():
        try:
            rm = mgr.client.get_registered_model(name)
            vs = mgr.client.search_model_versions(f"name='{name}'")
        except Exception:
            out.append(
                {
                    "model": name,
                    "checks": [
                        {"check": "Registered", "passed": False, "evidence": "not in registry"}
                    ],
                }
            )
            continue
        stages = {v.current_stage: v for v in vs}
        prod, stag = stages.get("Production"), stages.get("Staging")
        checks = [
            {
                "check": "Production version",
                "passed": prod is not None,
                "evidence": f"v{prod.version}" if prod else "none",
            },
            {
                "check": "Description",
                "passed": bool(rm.description),
                "evidence": (rm.description or "").splitlines()[0].strip("# ")[:60],
            },
            {
                "check": "Data hash on every version",
                "passed": all((v.tags or {}).get("data_hash") for v in vs),
                "evidence": ", ".join(
                    sorted({(v.tags or {}).get("data_hash", "?")[:8] for v in vs})
                ),
            },
            {
                "check": "Aliases",
                "passed": bool(rm.aliases),
                "evidence": ", ".join(f"{a}->v{v}" for a, v in sorted((rm.aliases or {}).items())),
            },
        ]
        if stag is not None:
            g = mgr.evaluate_promotion(key)
            checks.append(
                {
                    "check": f"Six gates for Staging v{stag.version}",
                    "passed": bool(g.get("all_passed")),
                    "evidence": f"{g.get('passed')}/{g.get('total_gates')} passed",
                }
            )
        out.append({"model": name, "checks": checks})
    return out


def overview() -> dict[str, Any]:
    entries = audit.read_all()
    counts: dict[str, int] = {}
    for e in entries:
        counts[e["event"]] = counts.get(e["event"], 0) + 1
    return {
        "risk_tier": {
            "level": "High",
            "reason": "The system shapes how students' learning outcomes are assessed. "
            "Education-assessment AI is listed as high-risk in Annex III of the EU AI Act, "
            "so the controls are set to that tier even though no student data is used.",
        },
        "raci": RACI,
        "policies": POLICIES,
        "model": model_checks(),
        "phase2_models": _safe(phase2_model_checks, []),
        "audit": {"verify": audit.verify(), "counts": counts, "recent": entries[-25:][::-1]},
    }
