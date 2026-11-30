"""
src/phase3/paper.py
===================
Generates a new AI254TA question paper: a CIE test (50 marks) or an SEE paper (100 marks,
Part A + Part B with OR choices) in the real SEE layout.

1. Render every blueprint into candidate questions (blueprints.py).
2. Novelty filter: TF-IDF cosine against all 118 past AI254TA questions. A candidate
   whose closest past question scores >= ``novelty_threshold`` is dropped, so the
   paper never repeats a past question.
3. Bloom's check: the Production model from the registry predicts each candidate's
   BT level. Disagreements are kept but flagged for faculty review.
4. Assembly as an integer linear program (scipy.optimize.milp): fill the RVCE Part-B
   layout (4+6, 4+6, 6+4, 5+5, 10 = 50 marks) subject to balanced CO marks, Bloom's
   mix, one use per blueprint and per scenario domain, and no two near-duplicate
   questions in the same paper. Blueprints already used by an approved paper are
   picked only when nothing else fits, and every such repeat is reported.
5. The paper is saved as JSON + PDF with full provenance, in status ``draft``. It
   becomes ``approved`` only through the governance sign-off step.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.phase3 import audit, versioning
from src.phase3.blueprints import BLUEPRINTS, fits_see_slot, render_all, render_see
from src.phase3.corpus import load_config, mlops_past_questions, state_dir

BT_NAMES = {1: "Remember", 2: "Understand", 3: "Apply", 4: "Analyze", 5: "Evaluate", 6: "Create"}
# Larger than every other objective term of a slot, so a repeat is chosen only as a last resort.
REPEAT_PENALTY = 100.0


def exam_cos(exam_cfg: dict) -> list[str]:
    return [f"CO{u}" for u in exam_cfg["units"]]


def _blueprint_hash() -> str:
    payload = json.dumps([bp.__dict__ for bp in BLUEPRINTS], sort_keys=True, default=str)
    return hashlib.md5(payload.encode()).hexdigest()


def _used_blueprints(avoid: list[str] | None) -> tuple[list[str], set[str]]:
    """Papers whose questions should not come back, and the blueprints they used.

    ``avoid=None`` means every approved paper. Passing the ids stored in a paper's
    provenance regenerates that paper exactly, even after later approvals.
    """
    if avoid is None:
        avoid = [p["paper_id"] for p in list_papers() if p["status"] == "approved"]
    used: set[str] = set()
    for paper_id in avoid:
        paper = load(paper_id)
        if paper is None:
            raise ValueError(f"Unknown paper {paper_id}")
        used |= {q["blueprint"] for q in paper["questions"]}
    return sorted(avoid), used


def score_candidates(
    exam: str, units: list[int] | None = None
) -> tuple[list[dict[str, Any]], np.ndarray]:
    cfg = load_config()["paper"]
    units = set(units or cfg["exams"][exam]["units"])
    return _score([c for c in render_all() if c["unit"] in units])


def _score(cands: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Novelty against every past AI254TA question + Bloom's check by the Production model."""
    past = mlops_past_questions()
    past_texts = [p["question"] for p in past]

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    vec.fit(past_texts + [c["question"] for c in cands])
    P = vec.transform(past_texts)
    C = vec.transform([c["question"] for c in cands])
    sim_past = cosine_similarity(C, P)
    sim_intra = cosine_similarity(C)

    model, version = versioning.production_model()
    if model is not None:
        proba = model.predict_proba([c["question"] for c in cands])
        classes = list(model.classes_)
    for i, c in enumerate(cands):
        j = int(sim_past[i].argmax())
        c["novelty"] = {
            "max_similarity": round(float(sim_past[i, j]), 4),
            "closest_past_id": past[j]["id"],
            "closest_past_question": past[j]["question"],
            "closest_past_exam": past[j]["exam"],
        }
        if model is not None:
            k = int(proba[i].argmax())
            pred = int(classes[k][1:])
            c["model_check"] = {
                "model_version": version,
                "predicted_bt": pred,
                "confidence": round(float(proba[i, k]), 4),
                "agrees": abs(pred - c["bt"]) <= 1,
                "exact": pred == c["bt"],
            }
        else:
            c["model_check"] = None
    return cands, sim_intra


def assemble(
    exam: str = "CIE-2",
    seed: int | None = None,
    exam_date: str | None = None,
    session: str | None = None,
    units: list[int] | None = None,
    avoid: list[str] | None = None,
) -> dict:
    """Assemble a paper. For a CIE, ``units`` is whatever the course teacher assigns to this
    test (CIE portions are not fixed); the config only supplies a default."""
    if exam.startswith("SEE"):
        return assemble_see(exam, seed, exam_date, session, avoid)
    full = load_config()
    cfg = full["paper"]
    seed = full["seed"] if seed is None else int(seed)
    exam_cfg = dict(cfg["exams"][exam])
    if units:
        bad = [u for u in units if u not in (1, 2, 3, 4, 5)]
        if bad:
            raise ValueError(f"Units must be between 1 and 5, got {bad}")
        exam_cfg["units"] = sorted(set(units))
    avoided, used = _used_blueprints(avoid)
    cands, sim_intra = score_candidates(exam, exam_cfg["units"])

    keep = [
        i for i, c in enumerate(cands) if c["novelty"]["max_similarity"] < cfg["novelty_threshold"]
    ]
    rejected_for_novelty = len(cands) - len(keep)
    seen_bp: set[str] = set()
    rejected_examples = []
    for i, c in sorted(enumerate(cands), key=lambda t: -t[1]["novelty"]["max_similarity"]):
        if i in keep or c["blueprint"] in seen_bp:
            continue
        seen_bp.add(c["blueprint"])
        rejected_examples.append(
            {
                "question": c["question"],
                "similarity": c["novelty"]["max_similarity"],
                "closest_past_question": c["novelty"]["closest_past_question"],
                "closest_past_exam": c["novelty"]["closest_past_exam"],
            }
        )
    cands = [cands[i] for i in keep]
    sim_intra = sim_intra[np.ix_(keep, keep)]

    # Slots in paper order: (question number, part, marks)
    slots: list[tuple[int, str, int]] = []
    for qi, parts in enumerate(cfg["layout"], start=1):
        if len(parts) == 1:
            slots.append((qi, "", parts[0]))
        else:
            for pi, m in enumerate(parts):
                slots.append((qi, "ab"[pi], m))

    var: list[tuple[int, int]] = []  # (candidate, slot)
    for ci, c in enumerate(cands):
        for si, (_, part, marks) in enumerate(slots):
            if c["marks"] != marks:
                continue
            if marks == 10 and not c["scenario"]:
                continue  # the single 10-mark question is the case study, as on RVCE papers
            var.append((ci, si))
    n = len(var)
    if n == 0:
        raise RuntimeError("No candidate fits the paper layout.")

    rng = random.Random(seed)
    obj = np.zeros(n)
    for k, (ci, si) in enumerate(var):
        c = cands[ci]
        novelty = 1.0 - c["novelty"]["max_similarity"]
        agree = 0.6 if (c["model_check"] and c["model_check"]["agrees"]) else 0.0
        repeat = REPEAT_PENALTY if c["blueprint"] in used else 0.0
        obj[k] = repeat - (1.0 * novelty + agree + rng.random() * 0.9)  # milp minimises

    rows, lo, hi = [], [], []

    def add(coeffs: dict[int, float], lb: float, ub: float) -> None:
        r = np.zeros(n)
        for k, v in coeffs.items():
            r[k] = v
        rows.append(r)
        lo.append(lb)
        hi.append(ub)

    by_slot: dict[int, list[int]] = {}
    by_cand: dict[int, list[int]] = {}
    for k, (ci, si) in enumerate(var):
        by_slot.setdefault(si, []).append(k)
        by_cand.setdefault(ci, []).append(k)

    for si in range(len(slots)):
        add({k: 1 for k in by_slot.get(si, [])}, 1, 1)

    for group_key in ("family", "domain"):
        groups: dict[str, list[int]] = {}
        for k, (ci, _) in enumerate(var):
            g = cands[ci][group_key]
            if g:
                groups.setdefault(g, []).append(k)
        for ks in groups.values():
            add({k: 1 for k in ks}, 0, 1)

    # At most three case-study questions keep the paper from reading like one long story.
    add({k: 1 for k, (ci, _) in enumerate(var) if cands[ci]["scenario"]}, 0, 3)

    # Every CO gets close to an equal share of the marks.
    share = cfg["max_marks"] / len(exam_cfg["units"])
    tol = cfg["co_balance_tolerance"]
    for co in exam_cos(exam_cfg):
        add(
            {k: cands[ci]["marks"] for k, (ci, _) in enumerate(var) if cands[ci]["co"] == co},
            share - tol,
            share + tol,
        )

    add(
        {k: cands[ci]["marks"] for k, (ci, _) in enumerate(var) if cands[ci]["bt"] >= 3},
        cfg["min_higher_order_marks"],
        cfg["max_marks"],
    )
    add(
        {k: cands[ci]["marks"] for k, (ci, _) in enumerate(var) if cands[ci]["bt"] <= 2},
        0,
        cfg["max_recall_marks"],
    )

    thr = cfg["intra_paper_threshold"]
    for a in range(len(cands)):
        for b in range(a + 1, len(cands)):
            if sim_intra[a, b] >= thr and cands[a]["blueprint"] != cands[b]["blueprint"]:
                coeffs = {k: 1 for k in by_cand.get(a, [])}
                coeffs.update({k: 1 for k in by_cand.get(b, [])})
                if len(coeffs) > 1:
                    add(coeffs, 0, 1)

    res = milp(
        c=obj,
        constraints=LinearConstraint(np.array(rows), np.array(lo), np.array(hi)),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        options={"time_limit": 30},
    )
    if res.x is None:
        raise RuntimeError(
            f"No paper fits units {exam_cfg['units']} with the CIE layout and rules "
            f"(balanced CO marks, enough higher-order marks). Change the units and try again."
        )
    chosen = {var[k][1]: var[k][0] for k in range(n) if res.x[k] > 0.5}

    questions = []
    for si, (qno, part, marks) in enumerate(slots):
        c = cands[chosen[si]]
        questions.append(
            {
                "no": f"{qno}{part}",
                "question": c["question"],
                "marks": marks,
                "bt": c["bt"],
                "bt_name": BT_NAMES[c["bt"]],
                "co": c["co"],
                "unit": c["unit"],
                "topic": c["topic"],
                "blueprint": c["blueprint"],
                "family": c.get("family", c["blueprint"]),
                "domain": c["domain"],
                "novelty": c["novelty"],
                "model_check": c["model_check"],
            }
        )
    paper = _finalise(
        exam,
        exam_cfg,
        seed,
        exam_date,
        questions,
        len(cands) + rejected_for_novelty,
        rejected_for_novelty,
        float(-res.fun),
        rejected_examples,
        avoided=avoided,
        used=used,
    )
    return paper


def _finalise(
    exam,
    exam_cfg,
    seed,
    exam_date,
    questions,
    n_cands,
    n_rejected,
    objective,
    rejected_examples,
    header: dict | None = None,
    layout: dict | None = None,
    fmt: str = "cie",
    avoided: list[str] | None = None,
    used: set[str] | None = None,
) -> dict:
    cfg = load_config()["paper"]
    marks_by_bt: dict[str, int] = {}
    marks_by_co: dict[str, int] = {}
    for q in questions:
        marks_by_bt[f"L{q['bt']}"] = marks_by_bt.get(f"L{q['bt']}", 0) + q["marks"]
        marks_by_co[q["co"]] = marks_by_co.get(q["co"], 0) + q["marks"]
    prod = versioning.version_in("Production")
    created = datetime.now(timezone.utc)
    paper_id = f"{exam}-{created.strftime('%Y%m%d-%H%M%S')}-s{seed}"
    paper = {
        "paper_id": paper_id,
        "status": "draft",
        "format": fmt,
        "layout": layout,
        "header": header
        or {
            "institution": "RV College of Engineering",
            "department": cfg["department"],
            "test": exam_cfg["title"],
            "date": exam_date or date.today().strftime("%d/%m/%Y"),
            "semester": cfg["semester"],
            "program": cfg["program"],
            "max_marks": cfg["max_marks"],
            "duration": cfg["duration"],
            "course_title": cfg["course_title"],
            "course_code": cfg["course_code"],
        },
        "questions": questions,
        "analytics": {
            "total_marks": (
                _effective_marks(questions, layout)
                if layout
                else sum(q["marks"] for q in questions)
            ),
            "printed_marks": sum(q["marks"] for q in questions),
            "marks_by_bt": dict(sorted(marks_by_bt.items())),
            "marks_by_co": dict(sorted(marks_by_co.items())),
            "higher_order_marks": sum(
                q["marks"] for q in questions if q["bt"] >= 3 and q.get("part", "B") == "B"
            ),
            "max_past_similarity": max(q["novelty"]["max_similarity"] for q in questions),
            "model_agreement": sum(
                1 for q in questions if q["model_check"] and q["model_check"]["agrees"]
            ),
            "needs_review": [
                q["no"] for q in questions if not (q["model_check"] and q["model_check"]["agrees"])
            ],
            "candidates_considered": n_cands,
            "rejected_as_too_similar": n_rejected,
            "rejected_examples": rejected_examples,
            "repeated_from_approved": [
                q["no"] for q in questions if q["blueprint"] in (used or set())
            ],
            "objective": round(objective, 3),
        },
        "provenance": {
            "exam": exam,
            "units": exam_cfg.get("units"),
            "seed": seed,
            "generated_at": created.isoformat(timespec="seconds"),
            "model": load_config()["model"]["registry_name"],
            "model_version": prod["version"] if prod else None,
            "blueprint_hash": _blueprint_hash(),
            "avoided_papers": avoided or [],
            "past_paper_count": len(mlops_past_questions()),
            "novelty_threshold": cfg["novelty_threshold"],
            "solver": "scipy.optimize.milp (HiGHS)",
        },
        "approval": None,
    }
    save(paper)
    audit.record(
        "paper.generated",
        "question-setter",
        {
            "paper_id": paper_id,
            "exam": exam,
            "seed": seed,
            "model_version": paper["provenance"]["model_version"],
            "max_past_similarity": paper["analytics"]["max_past_similarity"],
            "needs_review": paper["analytics"]["needs_review"],
        },
    )
    return paper


def _dir():
    d = state_dir() / "papers"
    d.mkdir(exist_ok=True)
    return d


def save(paper: dict) -> None:
    (_dir() / f"{paper['paper_id']}.json").write_text(json.dumps(paper, indent=2), encoding="utf-8")


def load(paper_id: str) -> dict | None:
    p = _dir() / f"{paper_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def list_papers() -> list[dict]:
    out = []
    for p in sorted(_dir().glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        d = json.loads(p.read_text(encoding="utf-8"))
        out.append(
            {
                "paper_id": d["paper_id"],
                "status": d["status"],
                "exam": d["provenance"]["exam"],
                "seed": d["provenance"]["seed"],
                "generated_at": d["provenance"]["generated_at"],
                "model_version": d["provenance"]["model_version"],
            }
        )
    return out


def approve(
    paper_id: str, reviewer_role: str, decision: str, note: str = "", reviewer: str | None = None
) -> dict:
    """Human sign-off. Only an approved paper may be released (exported as final)."""
    paper = load(paper_id)
    if paper is None:
        raise ValueError(f"Unknown paper {paper_id}")
    from src.phase3.governance import paper_checks

    checks = paper_checks(paper, ignore_approval=True)
    blocking = [c for c in checks if not c["passed"] and c["blocking"]]
    if decision == "approve" and blocking:
        return {"approved": False, "reason": "Blocking checks failed", "checks": checks}
    paper["status"] = "approved" if decision == "approve" else "rejected"
    paper["approval"] = {
        "decision": decision,
        "role": reviewer_role,
        "by": reviewer,
        "note": note,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save(paper)
    audit.record(f"paper.{paper['status']}", reviewer_role, {"paper_id": paper_id, "note": note})
    return {"approved": decision == "approve", "paper": paper}


# ── SEE (semester end examination) ────────────────────────────────────────────


def see_formats() -> dict[str, dict]:
    return load_config()["see"]["formats"]


def _effective_marks(questions: list[dict], layout: dict) -> int:
    """Marks a student can score: all of Part A, Q2, and one question of every OR pair."""
    by_main: dict[int, int] = {}
    part_a = 0
    for q in questions:
        if q.get("part") == "A":
            part_a += q["marks"]
        else:
            by_main[q["main"]] = by_main.get(q["main"], 0) + q["marks"]
    total = part_a + sum(by_main.get(m["no"], 0) for m in layout["part_b"] if m.get("compulsory"))
    for a, b in layout["or_pairs"]:
        total += max(by_main.get(a, 0), by_main.get(b, 0))
    return total


def assemble_see(
    exam: str = "SEE",
    seed: int | None = None,
    exam_date: str | None = None,
    session: str | None = None,
    avoid: list[str] | None = None,
) -> dict:
    full = load_config()
    cfg, see = full["paper"], full["see"]
    fmt = see["formats"][exam]
    seed = full["seed"] if seed is None else int(seed)
    avoided, used = _used_blueprints(avoid)
    cands, sim_intra = _score(render_see())

    keep = [
        i for i, c in enumerate(cands) if c["novelty"]["max_similarity"] < cfg["novelty_threshold"]
    ]
    rejected = len(cands) - len(keep)
    seen_bp: set[str] = set()
    rejected_examples = []
    for i, c in sorted(enumerate(cands), key=lambda t: -t[1]["novelty"]["max_similarity"]):
        if i in keep or c["blueprint"] in seen_bp:
            continue
        seen_bp.add(c["blueprint"])
        rejected_examples.append(
            {
                "question": c["question"],
                "similarity": c["novelty"]["max_similarity"],
                "closest_past_question": c["novelty"]["closest_past_question"],
                "closest_past_exam": c["novelty"]["closest_past_exam"],
            }
        )
    cands = [cands[i] for i in keep]
    sim_intra = sim_intra[np.ix_(keep, keep)]

    # Slots: (label, part, main question, unit or None, marks)
    slots: list[tuple[str, str, int, int | None, int]] = []
    for i, m in enumerate(fmt["part_a"], start=1):
        slots.append((f"1.{i}", "A", 1, None, m))
    for q in fmt["part_b"]:
        for j, m in enumerate(q["marks"]):
            slots.append((f"{q['num']}{'abc'[j]}", "B", q["num"], q["unit"], m))

    var: list[tuple[int, int]] = []
    for ci, c in enumerate(cands):
        for si, (_, part, _main, unit, marks) in enumerate(slots):
            if part == "A":
                ok = c["kind"] == "short" and marks in c["marks_options"]
            else:
                ok = (
                    c["kind"] == "long"
                    and c["unit"] == unit
                    and fits_see_slot(c["marks_options"], marks)
                )
            if ok:
                var.append((ci, si))
    n = len(var)
    rng = random.Random(seed)
    obj = np.zeros(n)
    for k, (ci, si) in enumerate(var):
        c = cands[ci]
        novelty = 1.0 - c["novelty"]["max_similarity"]
        agree = 0.6 if (c["model_check"] and c["model_check"]["agrees"]) else 0.0
        # Real SEE papers put the case studies in the 8-10 mark parts.
        case = 0.4 if (c["scenario"] and slots[si][4] >= 8) else 0.0
        repeat = REPEAT_PENALTY if c["blueprint"] in used else 0.0
        obj[k] = repeat - (novelty + agree + case + rng.random() * 0.9)

    rows, lo, hi = [], [], []

    def add(coeffs: dict[int, float], lb: float, ub: float) -> None:
        r = np.zeros(n)
        for k, v in coeffs.items():
            r[k] = v
        rows.append(r)
        lo.append(lb)
        hi.append(ub)

    by_slot: dict[int, list[int]] = {}
    by_cand: dict[int, list[int]] = {}
    for k, (ci, si) in enumerate(var):
        by_slot.setdefault(si, []).append(k)
        by_cand.setdefault(ci, []).append(k)
    for si in range(len(slots)):
        if not by_slot.get(si):
            raise RuntimeError(f"No question fits slot {slots[si][0]} ({slots[si][4]} marks)")
        add({k: 1 for k in by_slot[si]}, 1, 1)

    for group_key in ("family", "domain"):
        groups: dict[str, list[int]] = {}
        for k, (ci, _) in enumerate(var):
            g = cands[ci][group_key]
            if g:
                groups.setdefault(g, []).append(k)
        for ks in groups.values():
            add({k: 1 for k in ks}, 0, 1)

    # At most one case study per main question, and a cap across the paper.
    mains = sorted({sl[2] for sl in slots if sl[1] == "B"})
    for mq in mains:
        add(
            {
                k: 1
                for k, (ci, si) in enumerate(var)
                if slots[si][2] == mq and cands[ci]["scenario"]
            },
            0,
            1,
        )
    add({k: 1 for k, (ci, _) in enumerate(var) if cands[ci]["scenario"]}, 0, see["max_scenarios"])

    # Part A spreads across all five units (two each where there are ten or more slots).
    per_unit = 2 if len(fmt["part_a"]) >= 10 else 1
    for u in range(1, 6):
        add(
            {
                k: 1
                for k, (ci, si) in enumerate(var)
                if slots[si][1] == "A" and cands[ci]["unit"] == u
            },
            per_unit,
            len(fmt["part_a"]),
        )

    add(
        {
            k: slots[si][4]
            for k, (ci, si) in enumerate(var)
            if slots[si][1] == "B" and cands[ci]["bt"] >= 3
        },
        see["min_higher_order_part_b"],
        1000,
    )

    # Fairness: the two options of an OR pair must be about equally demanding, so a
    # student's choice does not decide how hard their paper is. Both questions carry
    # 16 marks, so bounding the gap in BT x marks bounds the gap in mean BT level.
    gap = full["fairness"]["max_or_bt_gap"] * 16
    for qa, qb in [(3, 4), (5, 6), (7, 8), (9, 10)]:
        coeffs: dict[int, float] = {}
        for k, (ci, si) in enumerate(var):
            if slots[si][1] == "B" and slots[si][2] in (qa, qb):
                sign = 1 if slots[si][2] == qa else -1
                coeffs[k] = sign * cands[ci]["bt"] * slots[si][4]
        add(coeffs, -gap, gap)

    thr = cfg["intra_paper_threshold"]
    for a in range(len(cands)):
        for b in range(a + 1, len(cands)):
            if sim_intra[a, b] >= thr and cands[a]["blueprint"] != cands[b]["blueprint"]:
                coeffs = {k: 1 for k in by_cand.get(a, [])}
                coeffs.update({k: 1 for k in by_cand.get(b, [])})
                if len(coeffs) > 1:
                    add(coeffs, 0, 1)

    res = milp(
        c=obj,
        constraints=LinearConstraint(np.array(rows), np.array(lo), np.array(hi)),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        options={"time_limit": 60},
    )
    if res.x is None:
        raise RuntimeError(f"No feasible SEE paper: {res.message}")
    chosen = {var[k][1]: var[k][0] for k in range(n) if res.x[k] > 0.5}

    questions = []
    for si, (label, part, main, _unit, marks) in enumerate(slots):
        c = cands[chosen[si]]
        questions.append(
            {
                "no": label,
                "part": part,
                "main": main,
                "question": c["question"],
                "marks": marks,
                "bt": c["bt"],
                "bt_name": BT_NAMES[c["bt"]],
                "co": c["co"],
                "unit": c["unit"],
                "topic": c["topic"],
                "blueprint": c["blueprint"],
                "family": c.get("family", c["blueprint"]),
                "domain": c["domain"],
                "novelty": c["novelty"],
                "model_check": c["model_check"],
            }
        )

    session = session or fmt["session_default"]
    created_tag = hashlib.md5(f"{exam}{seed}{session}".encode()).hexdigest()[:6].upper()
    header = {
        "institution": "RV College of Engineering",
        "department": "Artificial Intelligence and Machine Learning",
        "course_title": "Machine Learning Operations",
        "course_code": cfg["course_code"],
        # A clearly generated reference, never a real exam-cell paper ID.
        "paper_ref": f"QC-{created_tag}",
        "exam_line": fmt["exam_line"].format(session=session),
        "session": session,
        "time": fmt["time"],
        "max_marks": 100,
        "columns": fmt["columns"],
        "date": exam_date or date.today().strftime("%d/%m/%Y"),
        "instructions": [
            "Answer all questions from Part A. Part A questions should be answered in first "
            "three pages of the answer book only.",
            "Answer Five full questions from Part B. In Part B question number 2 is compulsory. "
            "Answer any one full question from 3 and 4, 5 and 6, 7 and 8, 9 and 10.",
        ],
    }
    layout = {
        "part_a": [sl[0] for sl in slots if sl[1] == "A"],
        "part_b": [
            {
                "no": q["num"],
                "unit": q["unit"],
                "compulsory": bool(q.get("compulsory")),
                "parts": [f"{q['num']}{'abc'[j]}" for j in range(len(q["marks"]))],
            }
            for q in fmt["part_b"]
        ],
        "or_pairs": [[3, 4], [5, 6], [7, 8], [9, 10]],
    }
    return _finalise(
        exam,
        {"title": fmt["label"]},
        seed,
        exam_date,
        questions,
        len(cands) + rejected,
        rejected,
        float(-res.fun),
        rejected_examples,
        header=header,
        layout=layout,
        fmt="see",
        avoided=avoided,
        used=used,
    )
