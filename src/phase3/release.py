"""
src/phase3/release.py
=====================
Evidence for release decisions on the Phase 3 Bloom's model.

* Canary: a share of /phase3/classify traffic goes to a Staging version. ``evaluate_canary``
  replays labelled post-release traffic through the same split and also scores both
  versions on every request (shadow comparison), so the decision rests on more than the
  canary's small share.
* Release check: after a promotion, the new Production version and the version it replaced
  are scored on the same post-release traffic. If the new one is clearly worse, the check
  recommends a rollback and says by how much.

"Post-release traffic" is the golden set (never trained on by any version) rewritten in the
style of the latest drift window: case-study preambles for covariate drift, OCR damage for
data-quality drift, and so on. Each question keeps the Bloom's level printed on its paper,
so accuracy can be measured.
"""

from __future__ import annotations

import json
import random
import time
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

from src.phase3 import audit, versioning
from src.phase3.bloom_model import golden_split
from src.phase3.corpus import load_config, state_dir

LABELLED_MODES = ("none", "temporal", "scenario", "ocr_noise", "label_shift")


# ── Post-release traffic ──────────────────────────────────────────────────────


def _latest_style() -> tuple[str, float]:
    from src.phase3 import drift

    last = (drift.history(1) or [None])[-1]
    if last and last["mode"] in LABELLED_MODES:
        return last["mode"], float(last["severity"])
    return "none", 0.0


def traffic(mode: str | None = None, severity: float | None = None, seed: int = 0) -> dict:
    """Labelled questions no version trained on, in the style of the latest drift."""
    from src.phase3 import drift

    if mode is None:
        mode, sev = _latest_style()
        severity = sev if severity is None else severity
    severity = 0.6 if severity is None else severity
    rng = random.Random(seed)
    _, golden = golden_split()
    rows = [dict(r) for r in golden]
    rng.shuffle(rows)
    n = int(round(len(rows) * severity)) if mode != "none" else 0
    if mode == "scenario":
        for r in rows[:n]:
            r["question"] = (
                f"{rng.choice(drift.SCENARIO_PREAMBLES)} With reference to this case, "
                f"{r['question'][0].lower()}{r['question'][1:]}"
            )
    elif mode == "ocr_noise":
        for r in rows[:n]:
            r["question"] = drift._ocr_corrupt(r["question"], rng)
    elif mode == "temporal":
        rows.sort(key=lambda r: r["batch"] != "2023")
    elif mode == "label_shift":
        l1 = [r for r in rows if r["blooms_level"] == "L1"]
        rows = rows + [dict(r) for r in rng.choices(l1, k=n)] if l1 else rows
    return {"mode": mode, "severity": severity, "rows": rows}


def _score(model, rows: list[dict]) -> dict[str, Any]:
    y = [r["blooms_level"] for r in rows]
    pred = list(model.predict([r["question"] for r in rows]))
    return {
        "n": len(rows),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1_macro": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "pred": pred,
    }


def _strip(s: dict) -> dict:
    return {k: v for k, v in s.items() if k != "pred"}


# ── Canary ────────────────────────────────────────────────────────────────────

_LIVE: dict[str, int] = {}


def _canary_file():
    return state_dir() / "canary.json"


def canary_status() -> dict[str, Any]:
    f = _canary_file()
    st = json.loads(f.read_text()) if f.exists() else {"active": False}
    if st.get("active"):
        v = next((x for x in versioning.list_versions() if x["version"] == st["version"]), None)
        if not v or v["stage"] != "Staging":
            st["active"] = False  # promoted, archived or gone: the canary has ended
    st["live_requests"] = dict(_LIVE)
    st["default_ratio"] = load_config()["release"]["canary_ratio"]
    return st


def _save(st: dict) -> None:
    st = {k: v for k, v in st.items() if k not in ("live_requests", "default_ratio")}
    _canary_file().write_text(json.dumps(st, indent=2))


def start_canary(version: int, ratio: float, by: str = "course-coordinator") -> dict:
    v = next((x for x in versioning.list_versions() if x["version"] == version), None)
    if not v or v["stage"] != "Staging":
        raise ValueError(f"v{version} is not in Staging; only a Staging version can be a canary")
    if not 0 < ratio <= 0.5:
        raise ValueError("Canary share must be above 0 and at most 50% of traffic")
    prod = versioning.version_in("Production")
    st = {
        "active": True,
        "version": version,
        "production": prod["version"] if prod else None,
        "ratio": ratio,
        "started": time.time(),
        "by": by,
    }
    _LIVE.clear()
    _save(st)
    audit.record("canary.started", by, {"version": version, "ratio": ratio})
    return canary_status()


def stop_canary(by: str = "course-coordinator", reason: str = "stopped") -> dict:
    st = canary_status()
    if st.get("active"):
        audit.record("canary.stopped", by, {"version": st["version"], "reason": reason})
    st["active"] = False
    _save(st)
    return canary_status()


def route(rng: random.Random | None = None):
    """(model, version, arm) for one live request, honouring an active canary."""
    rng = rng or random
    st = canary_status()
    if st.get("active") and rng.random() < st["ratio"]:
        model, version, arm = versioning.load_version(st["version"]), st["version"], "canary"
    else:
        model, version = versioning.production_model()
        arm = "production"
    _LIVE[f"v{version}"] = _LIVE.get(f"v{version}", 0) + 1
    return model, version, arm


def evaluate_canary(seed: int = 0) -> dict[str, Any]:
    st = canary_status()
    if not st.get("active"):
        raise ValueError("No canary is running. Start one on a Staging version first.")
    cfg = load_config()["release"]
    t = traffic(seed=seed)
    rows = t["rows"]
    prod_model, prod_v = versioning.production_model()
    can_model = versioning.load_version(st["version"])
    rng = random.Random(seed)
    arms = ["canary" if rng.random() < st["ratio"] else "production" for _ in rows]
    shadow_prod, shadow_can = _score(prod_model, rows), _score(can_model, rows)
    split = {}
    for arm, s in (("production", shadow_prod), ("canary", shadow_can)):
        idx = [i for i, a in enumerate(arms) if a == arm]
        correct = sum(s["pred"][i] == rows[i]["blooms_level"] for i in idx)
        split[arm] = {"n": len(idx), "accuracy": round(correct / len(idx), 4) if idx else None}
    delta = round(shadow_can["accuracy"] - shadow_prod["accuracy"], 4)
    f1_delta = round(shadow_can["f1_macro"] - shadow_prod["f1_macro"], 4)
    worse = (
        -delta > cfg["max_accuracy_drop"] or -f1_delta > load_config()["gates"]["max_f1_regression"]
    )
    verdict = "stop" if worse else "promote"
    res = {
        "canary_version": st["version"],
        "production_version": prod_v,
        "ratio": st["ratio"],
        "traffic": {"mode": t["mode"], "severity": t["severity"], "n": len(rows)},
        "split": split,
        "shadow": {"production": _strip(shadow_prod), "canary": _strip(shadow_can)},
        "accuracy_delta": delta,
        "f1_delta": f1_delta,
        "verdict": verdict,
    }
    st["last_evaluation"] = res
    _save(st)
    audit.record(
        "canary.evaluated",
        "release-check",
        {
            "version": st["version"],
            "vs": prod_v,
            "accuracy": shadow_can["accuracy"],
            "production_accuracy": shadow_prod["accuracy"],
            "verdict": verdict,
        },
    )
    return res


# ── Post-release check ────────────────────────────────────────────────────────


def previous_production() -> dict | None:
    prod = versioning.version_in("Production")
    served = [
        v
        for v in versioning.list_versions()
        if v["stage"] == "Archived"
        and v["tags"].get("retired_from_production")
        and (not prod or v["version"] != prod["version"])
    ]
    return max(served, key=lambda v: float(v["tags"]["retired_from_production"]), default=None)


def release_check(seed: int = 0) -> dict[str, Any]:
    """Score the current Production version against the one it replaced, on new traffic."""
    cfg = load_config()
    prod = versioning.version_in("Production")
    prev = previous_production()
    if not prod or not prev:
        raise ValueError("Needs a Production version and a previously served one to compare.")
    t = traffic(seed=seed)
    new = _score(versioning.load_version(prod["version"]), t["rows"])
    old = _score(versioning.load_version(prev["version"]), t["rows"])
    acc_drop = round(old["accuracy"] - new["accuracy"], 4)
    f1_drop = round(old["f1_macro"] - new["f1_macro"], 4)
    worse = (
        acc_drop > cfg["release"]["max_accuracy_drop"]
        or f1_drop > cfg["gates"]["max_f1_regression"]
    )
    changed = [i for i, (a, b) in enumerate(zip(new["pred"], old["pred"])) if a != b]
    truth = [r["blooms_level"] for r in t["rows"]]
    flips = {
        "now_wrong": sum(old["pred"][i] == truth[i] != new["pred"][i] for i in changed),
        "now_right": sum(old["pred"][i] != truth[i] == new["pred"][i] for i in changed),
    }
    flips["still_wrong"] = len(changed) - flips["now_wrong"] - flips["now_right"]
    res = {
        "production": prod["version"],
        "previous": prev["version"],
        "traffic": {"mode": t["mode"], "severity": t["severity"], "n": len(t["rows"])},
        "new": _strip(new),
        "old": _strip(old),
        "accuracy_drop": acc_drop,
        "f1_drop": f1_drop,
        "changed_predictions": len(changed),
        "flips": flips,
        "verdict": "rollback" if worse else "keep",
        "limits": {
            "max_accuracy_drop": cfg["release"]["max_accuracy_drop"],
            "max_f1_drop": cfg["gates"]["max_f1_regression"],
        },
    }
    audit.record(
        "release.checked",
        "release-check",
        {
            "production": prod["version"],
            "previous": prev["version"],
            "accuracy": new["accuracy"],
            "previous_accuracy": old["accuracy"],
            "verdict": res["verdict"],
        },
    )
    return res
