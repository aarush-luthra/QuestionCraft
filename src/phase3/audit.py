"""
src/phase3/audit.py
===================
Append-only, hash-chained audit trail. Every governance-relevant event (drift alarm,
retrain, gate decision, promotion, rollback, paper generation, paper approval) is one
JSON line whose ``hash`` covers the previous line's hash, so any edit to history breaks
the chain and ``verify()`` reports where.

A hash chain alone does not stop someone who can edit the file from rewriting every line
and recomputing all hashes. So after each event the chain head (sequence number + hash)
is **anchored outside the log**, in the MLflow tracking store:

* one run per event in the experiment ``questioncraft_audit_anchor`` with params
  ``seq`` and ``head`` (MLflow params cannot be changed once logged), and
* experiment tags ``audit_seq`` / ``audit_head`` pointing at the latest anchor.

``verify()`` checks the chain and then that the log still contains the anchored entry with
the anchored hash, which catches rewrites and truncation as well as single-line edits.

Who did what: requests made through the dashboard run inside ``acting_as(user)``, so each
entry records the signed-in user and their real role, not a role the caller typed in.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from src.phase3.corpus import state_dir

logger = logging.getLogger("questioncraft.phase3.audit")
_LOCK = threading.Lock()
GENESIS = "0" * 64
ANCHOR_EXPERIMENT = "questioncraft_audit_anchor"
_ACTOR: contextvars.ContextVar[dict | None] = contextvars.ContextVar("qc_actor", default=None)


@contextmanager
def acting_as(user: dict[str, str] | None):
    """Attribute every audit entry written inside this block to ``user``."""
    token = _ACTOR.set(user)
    try:
        yield
    finally:
        _ACTOR.reset(token)


def _path():
    return state_dir() / "audit_log.jsonl"


def _digest(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def read_all() -> list[dict[str, Any]]:
    p = _path()
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


def record(event: str, actor_role: str, details: dict[str, Any], actor: str | None = None) -> dict:
    user = _ACTOR.get()
    with _LOCK:
        entries = read_all()
        entry = {
            "seq": len(entries) + 1,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "actor": actor or (user["username"] if user else "questioncraft-pipeline"),
            "role": user["role"] if user else actor_role,
            "details": details,
            "prev_hash": entries[-1]["hash"] if entries else GENESIS,
        }
        entry["hash"] = _digest(entry)
        with open(_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        _anchor(entry["seq"], entry["hash"])
        return entry


# ── External anchor (MLflow) ──────────────────────────────────────────────────


def _anchor_experiment(create: bool):
    from src.phase3 import versioning

    client = versioning._client()
    exp = client.get_experiment_by_name(ANCHOR_EXPERIMENT)
    if exp is None and create:
        exp_id = client.create_experiment(
            ANCHOR_EXPERIMENT,
            artifact_location=(versioning.artifact_root() / "audit_anchor").as_uri(),
        )
        exp = client.get_experiment(exp_id)
    return client, exp


def _anchor(seq: int, head: str) -> None:
    try:
        client, exp = _anchor_experiment(create=True)
        run = client.create_run(exp.experiment_id, run_name=f"audit-{seq}")
        client.log_param(run.info.run_id, "seq", str(seq))
        client.log_param(run.info.run_id, "head", head)
        client.set_terminated(run.info.run_id)
        client.set_experiment_tag(exp.experiment_id, "audit_seq", str(seq))
        client.set_experiment_tag(exp.experiment_id, "audit_head", head)
    except Exception as e:  # pragma: no cover - the log itself must never fail
        logger.warning("Could not anchor audit head in MLflow: %s", e)


def anchor_state() -> dict[str, Any] | None:
    try:
        _, exp = _anchor_experiment(create=False)
    except Exception:
        return None
    if exp is None or "audit_seq" not in (exp.tags or {}):
        return None
    return {"seq": int(exp.tags["audit_seq"]), "head": exp.tags["audit_head"]}


def reset_anchor(reason: str) -> None:
    """Start a new chain on purpose (demo reset). The old anchors stay as MLflow runs."""
    try:
        client, exp = _anchor_experiment(create=True)
        client.set_experiment_tag(exp.experiment_id, "audit_seq", "0")
        client.set_experiment_tag(exp.experiment_id, "audit_head", GENESIS)
        client.set_experiment_tag(exp.experiment_id, "last_reset_reason", reason)
    except Exception as e:  # pragma: no cover
        logger.warning("Could not reset audit anchor: %s", e)


def verify() -> dict[str, Any]:
    prev = GENESIS
    entries = read_all()
    for e in entries:
        if e.get("prev_hash") != prev or _digest(e) != e.get("hash"):
            return {
                "valid": False,
                "entries": len(entries),
                "broken_at": e.get("seq"),
                "reason": "Hash chain broken: an entry was edited.",
            }
        prev = e["hash"]
    out: dict[str, Any] = {
        "valid": True,
        "entries": len(entries),
        "head": prev[:12] if entries else None,
    }
    anchor = anchor_state()
    out["anchor"] = anchor and {"seq": anchor["seq"], "head": anchor["head"][:12]}
    if anchor and anchor["seq"] > 0:
        if anchor["seq"] > len(entries):
            out.update(
                valid=False,
                broken_at=len(entries) + 1,
                reason=f"Log is shorter than the MLflow anchor (entry {anchor['seq']}): entries were deleted.",
            )
        elif entries[anchor["seq"] - 1]["hash"] != anchor["head"]:
            out.update(
                valid=False,
                broken_at=anchor["seq"],
                reason="Log no longer matches the hash anchored in MLflow: history was rewritten.",
            )
    return out
