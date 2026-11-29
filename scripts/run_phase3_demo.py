"""
scripts/run_phase3_demo.py
==========================
End-to-end Phase 3 walkthrough for evaluators. Runs every requirement in order:

  1  Data / model drift: induce several kinds of drift and show detection + monitoring
  2  Model versioning: retrain on drift, gate, promote, archive, refuse a bad candidate, roll back
  3  Dashboard: everything here is visible at http://127.0.0.1:8000/dashboard
  4  Governance: audit chain, model card, paper checks, human sign-off
  +  Output: a new AI254TA CIE paper (PDF + JSON) in reports/phase3/sample/

Usage:
    python scripts/run_phase3_demo.py            # keep existing registry history
    python scripts/run_phase3_demo.py --reset    # start from v1 (removes the Phase 3 model + state)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.phase3 import audit, drift, governance, paper, versioning  # noqa: E402
from src.phase3.corpus import load_config, state_dir  # noqa: E402
from src.phase3.render import paper_pdf  # noqa: E402
from src.registry.model_manager import ModelRegistryManager  # noqa: E402

W = 78


def h(title: str) -> None:
    print("\n" + "=" * W + f"\n  {title}\n" + "=" * W)


def drift_line(r: dict) -> None:
    perf = r.get("performance") or {}
    on = [k for k, v in r["signals"].items() if v]
    print(
        f"  {r['mode']:<12} status={r['status']:<8} share={r['drift_share']:.2f} "
        f"auc={r['domain_auc']:.2f} acc={perf.get('window_accuracy', '-')!s:<6} "
        f"signals={','.join(on) or '-'}\n  {'':<12} action={r['recommendation']['action']}: "
        f"{r['recommendation']['text'][:110]}"
    )


def versions_table() -> None:
    for v in versioning.list_versions():
        print(
            f"  v{v['version']:<3} {v['stage']:<11} {v['tags'].get('recipe', ''):<18} "
            f"F1={v['metrics'].get('golden_f1_macro', 0):.3f} acc={v['metrics'].get('golden_accuracy', 0):.3f} "
            f"data={v['tags'].get('data_hash', '')[:8]} parent=v{v['tags'].get('parent_version', '-')}"
        )


def reset() -> None:
    client = versioning._client()
    name = load_config()["model"]["registry_name"]
    try:
        client.delete_registered_model(name)
        print(f"  removed registered model {name} (experiment runs are kept as history)")
    except Exception:
        pass
    d = state_dir()
    for p in d.iterdir():
        if p.name not in ("sample", ".auth_secret"):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    # The audit log was deleted on purpose: start a new chain in the MLflow anchor too,
    # otherwise verify() would (correctly) report the deletion as tampering.
    audit.reset_anchor("run_phase3_demo.py --reset")
    versioning._MODEL_CACHE.clear()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--exam", default="CIE-2")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--date", default=None, help="Exam date printed on the paper, dd/mm/yyyy")
    args = ap.parse_args()

    if args.reset:
        h("RESET")
        reset()

    h("0 · Phase 2 registry (exact copy from the phase2-deployment branch)")
    from src.registry.phase2_import import import_registry

    print(" ", import_registry(versioning.tracking_uri())["models"])
    for key in ("difficulty", "blooms", "ct"):
        g = ModelRegistryManager(versioning.tracking_uri()).evaluate_promotion(key)
        print(
            f"  {key:<10} v{g['candidate_version']} Staging vs v{g['production_version']} Production: "
            f"{g['passed']}/{g['total_gates']} Phase 2 gates passed"
        )

    h("0b · Bootstrap: Phase 3 model v1 into the same registry")
    print(" ", versioning.bootstrap())
    versions_table()

    h("1 · DATA / MODEL DRIFT: induce it, detect it, monitor it")
    print(
        "  Window: 80 questions. Reference: half of the data era the Production model was built on."
    )
    for mode, sev in [
        ("none", 0.0),
        ("temporal", 0.8),
        ("scenario", 0.6),
        ("ocr_noise", 0.6),
        ("domain", 0.6),
        ("label_shift", 0.6),
    ]:
        drift_line(drift.run(mode, sev, seed=42))
    print("  Logged to MLflow experiment 'questioncraft_phase3_monitoring', TensorBoard")
    print("  (reports/phase3/tensorboard), Prometheus gauges on /metrics, and the audit trail.")

    h("2 · MODEL VERSIONING: every version exists for a recorded reason")
    print("  Temporal drift raised a concept-drift alarm -> retrain with the 2023 papers.")
    r = versioning.train_version("drift-retrain", triggered_by="drift.alarm:temporal")
    print(
        f"  registered v{r['version']} in Staging · golden F1 {r['metrics']['golden_f1_macro']:.3f}"
    )
    res = versioning.promote(r["version"])
    print(
        f"  promote v{r['version']}: {'PROMOTED' if res['promoted'] else 'REFUSED'} (replaced v{res.get('replaced')})"
    )
    print("  Re-check temporal traffic against the new Production version:")
    drift_line(drift.run("temporal", 0.8, seed=42))

    r = versioning.train_version("verb-features", triggered_by="feature-upgrade")
    res = versioning.promote(r["version"])
    print(
        f"  v{r['version']} verb-features · F1 {r['metrics']['golden_f1_macro']:.3f}: "
        f"{'PROMOTED' if res['promoted'] else 'REFUSED'}"
    )

    r = versioning.train_version("unreviewed-labels", triggered_by="shortcut-retrain")
    res = versioning.promote(r["version"])
    failed = [c["gate"] for c in res["checks"] if not c["passed"]]
    print(
        f"  v{r['version']} unreviewed-labels · F1 {r['metrics']['golden_f1_macro']:.3f}: "
        f"{'PROMOTED' if res['promoted'] else 'REFUSED by gates: ' + ', '.join(failed)}"
    )
    versioning.archive(r["version"])  # refused candidates are archived, never served

    rb = versioning.rollback()
    print(f"  rollback drill: Production v{rb['from']} -> v{rb['to']}")
    res = versioning.promote(rb["from"])
    print(f"  re-promote v{rb['from']}: {'PROMOTED' if res['promoted'] else 'REFUSED'}")
    print()
    versions_table()

    h(f"OUTPUT · New AI254TA {args.exam} paper (no repeats of past papers)")
    p = paper.assemble(args.exam, seed=args.seed, exam_date=args.date)
    a = p["analytics"]
    for q in p["questions"]:
        print(f"  {q['no']:<3} [{q['marks']:>2}M BT{q['bt']} {q['co']}] {q['question']}")
    print(f"\n  marks by BT {a['marks_by_bt']} · by CO {a['marks_by_co']}")
    print(
        f"  closest past-paper match {a['max_past_similarity']:.2f} · "
        f"{a['rejected_as_too_similar']} of {a['candidates_considered']} candidates rejected as too similar"
    )

    h("4 · GOVERNANCE")
    for c in governance.paper_checks(p, ignore_approval=True):
        print(
            f"  [{'PASS' if c['passed'] else ('FAIL' if c['blocking'] else 'REVIEW')}] {c['check']}: {c['evidence']}"
        )
    appr = paper.approve(
        p["paper_id"],
        "course-coordinator",
        "approve",
        "Checked wording, marks and CO mapping against the syllabus.",
    )
    p = appr["paper"] if appr.get("paper") else p
    print(f"  human sign-off: {p['status'].upper()} by course-coordinator")
    for c in governance.model_checks()["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] model · {c['check']}: {c['evidence']}")
    print(f"  audit chain: {audit.verify()}")

    out = state_dir() / "sample"
    out.mkdir(exist_ok=True)
    pdf = out / f"AI254TA_{args.exam}_generated_paper.pdf"
    pdf.write_bytes(paper_pdf(p, governance.paper_checks(p)))
    (out / f"AI254TA_{args.exam}_generated_paper.json").write_text(
        json.dumps(p, indent=2), encoding="utf-8"
    )
    print(f"\n  paper PDF : {pdf.relative_to(ROOT)}")

    h("OUTPUT · SEE papers in both real layouts (drafts for faculty review)")
    for see_exam in ("SEE-2023", "SEE-2022"):
        sp = paper.assemble(see_exam, seed=args.seed)
        sa = sp["analytics"]
        spdf = out / f"AI254TA_{see_exam}_generated_paper.pdf"
        spdf.write_bytes(paper_pdf(sp, governance.paper_checks(sp)))
        (out / f"AI254TA_{see_exam}_generated_paper.json").write_text(
            json.dumps(sp, indent=2), encoding="utf-8"
        )
        print(
            f"  {see_exam}: {len(sp['layout']['part_a'])} Part A + Q2-Q10 · "
            f"{sa['total_marks']} marks ({sa['printed_marks']} printed) · "
            f"closest past {sa['max_past_similarity']:.2f} -> {spdf.relative_to(ROOT)}"
        )
    print("\n  dashboard : python scripts/serve.py  ->  http://127.0.0.1:8000/dashboard")


if __name__ == "__main__":
    main()
