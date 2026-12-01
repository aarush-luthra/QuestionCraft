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
  Fairness         equally demanding OR choices; model accuracy compared across question groups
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

# Official documents the policies are taken from. Article and subcategory numbers were
# checked against the publisher's text (EUR-Lex, NIST AIRC, UNESCO).
EU_AI_ACT = "https://eur-lex.europa.eu/eli/reg/2024/1689/oj"
NIST_RMF = "https://doi.org/10.6028/NIST.AI.100-1"
UNESCO = "https://www.unesco.org/en/artificial-intelligence/recommendation-ethics"
GDPR = "https://eur-lex.europa.eu/eli/reg/2016/679/oj"

FRAMEWORKS = [
    {
        "name": "EU AI Act",
        "full": "Regulation (EU) 2024/1689 (Artificial Intelligence Act)",
        "used_for": "Risk tier, oversight, logging, documentation, bias examination, monitoring",
        "url": EU_AI_ACT,
    },
    {
        "name": "NIST AI RMF 1.0",
        "full": "NIST AI 100-1, AI Risk Management Framework (2023)",
        "used_for": "Govern / Map / Measure / Manage cycle; fairness measurement",
        "url": NIST_RMF,
    },
    {
        "name": "UNESCO",
        "full": "Recommendation on the Ethics of Artificial Intelligence (2021)",
        "used_for": "Human oversight and determination; fairness and non-discrimination",
        "url": UNESCO,
    },
    {
        "name": "AICTE",
        "full": "AICTE Examination Reforms policy (2018)",
        "used_for": "Mapping questions to course outcomes and Bloom's levels",
        "url": None,
    },
    {
        "name": "GDPR / DPDP Act",
        "full": "GDPR Art. 5(1)(c); India's Digital Personal Data Protection Act, 2023",
        "used_for": "Data minimisation",
        "url": GDPR,
    },
    {
        "name": "Course text",
        "full": "Introducing MLOps (Treveil et al.), ch. 8: the eight-step governance template",
        "used_for": "How the governance process itself is organised",
        "url": None,
    },
]


def _src(doc: str, clause: str, url: str | None) -> dict[str, Any]:
    return {"doc": doc, "clause": clause, "url": url}


POLICIES = [
    {
        "id": "GOV-01",
        "name": "Human approval before release",
        "why": "A generated paper is a draft. Only a course coordinator can release it, and the decision is logged.",
        "sources": [
            _src("EU AI Act", "Art. 14 Human oversight", EU_AI_ACT),
            _src("UNESCO", "Human oversight and determination", UNESCO),
        ],
    },
    {
        "id": "GOV-02",
        "name": "Gated promotion",
        "why": "A model version reaches Production only if it beats the floors and does not regress against the current Production version on the same golden set.",
        "sources": [
            _src("EU AI Act", "Art. 15 Accuracy, robustness and cybersecurity", EU_AI_ACT),
            _src("NIST AI RMF", "MEASURE function", NIST_RMF),
        ],
    },
    {
        "id": "GOV-03",
        "name": "Academic integrity",
        "why": "No released question may sit within the novelty threshold of any past AI254TA question.",
        "sources": [
            _src("Institutional", "RVCE examination practice: no reuse of past questions", None)
        ],
    },
    {
        "id": "GOV-04",
        "name": "Outcome coverage",
        "why": "Course outcomes assigned to a CIE test share its marks about equally, with at least half the marks at Apply level or above.",
        "sources": [
            _src("AICTE", "Examination Reforms: map questions to COs and Bloom's levels", None),
            _src("NBA", "Outcome-based assessment: every CO assessed", None),
        ],
    },
    {
        "id": "GOV-05",
        "name": "Traceability",
        "why": "Every paper records its seed, model version, blueprint hash and avoided papers, so it can be regenerated exactly.",
        "sources": [_src("EU AI Act", "Art. 11 Technical documentation", EU_AI_ACT)],
    },
    {
        "id": "GOV-06",
        "name": "Tamper-evident audit trail",
        "why": "Each governance event is chained to the previous one with SHA-256, so edits to history are detectable.",
        "sources": [_src("EU AI Act", "Art. 12 Record-keeping", EU_AI_ACT)],
    },
    {
        "id": "GOV-07",
        "name": "Drift response is a decision, not a reflex",
        "why": "Alarms map to an action (retrain, fix the pipeline, block input). Retraining on corrupted or out-of-scope data is not allowed.",
        "sources": [
            _src("EU AI Act", "Art. 72 Post-market monitoring", EU_AI_ACT),
            _src("NIST AI RMF", "MANAGE 4.1 Post-deployment monitoring plans", NIST_RMF),
        ],
    },
    {
        "id": "GOV-08",
        "name": "Data minimisation",
        "why": "Only question text and paper metadata are processed. No student or faculty personal data is stored.",
        "sources": [
            _src("GDPR", "Art. 5(1)(c) Data minimisation", GDPR),
            _src("DPDP Act 2023", "Personal data limited to what the purpose needs", None),
        ],
    },
    {
        "id": "GOV-09",
        "name": "Fairness to students",
        "why": "The two options of every OR choice are equally demanding, and the model's accuracy is compared across question groups so a weaker group is caught before it skews a paper.",
        "sources": [
            _src("EU AI Act", "Art. 10(2)(f) Examination of possible biases", EU_AI_ACT),
            _src(
                "NIST AI RMF", "MEASURE 2.11 Fairness and bias evaluated and documented", NIST_RMF
            ),
            _src("UNESCO", "Fairness and non-discrimination", UNESCO),
        ],
    },
]

# Introducing MLOps (course text), ch. 8: the eight-step template, mapped to this project.
TEMPLATE = [
    (
        "Understand and classify the use case",
        "High-risk tier: AI that evaluates learning outcomes (EU AI Act Annex III 3(b))",
    ),
    ("Establish an ethical position", "GOV-01 human sign-off, GOV-09 fairness to students"),
    ("Establish responsibilities", "RACI: the course coordinator is accountable for every release"),
    ("Determine governance policies", "GOV-01 to GOV-09, each tied to an official source"),
    (
        "Integrate policies into the MLOps process",
        "Promotion gates, paper checks and the OR-parity constraint run inside the pipeline",
    ),
    (
        "Select tools for centralised governance",
        "MLflow registry and tags, hash-chained audit log anchored in MLflow",
    ),
    ("Engage and educate", "Model cards and the paper's examiner annex explain each decision"),
    (
        "Monitor and refine",
        "Drift checks map to actions; fairness gaps are re-measured on every version",
    ),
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
    max_gap = load_config()["fairness"]["max_or_bt_gap"]

    def mean_bt(m: int) -> float:
        sub = [q for q in qs if q.get("main") == m]
        return sum(q["bt"] * q["marks"] for q in sub) / max(1, sum(q["marks"] for q in sub))

    gaps = [(a, b, mean_bt(a), mean_bt(b)) for a, b in layout["or_pairs"]]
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
        (
            "OR choices equally demanding",
            all(abs(x - y) <= max_gap + 1e-9 for _, _, x, y in gaps),
            True,
            " · ".join(f"Q{a} {x:.1f} vs Q{b} {y:.1f}" for a, b, x, y in gaps)
            + f" (mean BT, gap ≤ {max_gap})",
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
            "evidence": f"{sum(c['passed'] for c in gates['checks'])}/{len(gates['checks'])} passed"
            + (
                " (the 5th gate, no regression vs Production, applies to candidates only)"
                if len(gates["checks"]) == 4
                else ""
            ),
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


GROUPINGS = [
    ("Question length", lambda r: "Short (≤ 4 marks)" if r["marks"] <= 4 else "Long (> 4 marks)"),
    ("Exam type", lambda r: "SEE" if "SEE" in r["exam"] else "CIE"),
    ("Paper batch", lambda r: f"{r['batch']} batch"),
]


def fairness_report() -> dict[str, Any]:
    """Production-model accuracy on the golden set, split by question group (GOV-09).

    No student data exists here, so fairness means the model treats every kind of
    question alike: a group it is clearly worse on would push wrong Bloom's levels
    onto exactly those questions.
    """
    cfg = load_config()["fairness"]
    try:
        model, version = versioning.production_model()
    except Exception:
        return {"version": None, "groups": []}
    from src.phase3.bloom_model import golden_split

    _, golden = golden_split()
    pred = model.predict([r["question"] for r in golden])
    out = []
    for name, key in GROUPINGS:
        acc: dict[str, list[int]] = {}
        for r, p in zip(golden, pred):
            a = acc.setdefault(key(r), [0, 0])
            a[0] += int(p == r["blooms_level"])
            a[1] += 1
        rows = [
            {"group": g, "n": n, "accuracy": round(c / n, 3)} for g, (c, n) in sorted(acc.items())
        ]
        judged = [x["accuracy"] for x in rows if x["n"] >= cfg["min_group_size"]]
        gap = round(max(judged) - min(judged), 3) if len(judged) > 1 else 0.0
        out.append(
            {"grouping": name, "groups": rows, "gap": gap, "passed": gap <= cfg["max_accuracy_gap"]}
        )
    return {"version": version, "max_gap": cfg["max_accuracy_gap"], "groups": out}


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
            "source": _src("EU AI Act", "Annex III, point 3(b)", EU_AI_ACT),
        },
        "frameworks": FRAMEWORKS,
        "template": [{"step": a, "here": b} for a, b in TEMPLATE],
        "fairness": _safe(fairness_report, {"version": None, "groups": []}),
        "raci": RACI,
        "policies": POLICIES,
        "model": model_checks(),
        "phase2_models": _safe(phase2_model_checks, []),
        "audit": {"verify": audit.verify(), "counts": counts, "recent": entries[-25:][::-1]},
    }
