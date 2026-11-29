"""
src/phase3/audit.py
===================
Append-only, hash-chained audit trail. Every governance-relevant event (drift alarm,
retrain, gate decision, promotion, rollback, paper generation, paper approval) is one
JSON line whose ``hash`` covers the previous line's hash, so any edit to history breaks
the chain and ``verify()`` reports where.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from typing import Any

from src.phase3.corpus import state_dir

_LOCK = threading.Lock()
GENESIS = "0" * 64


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
    with _LOCK:
        entries = read_all()
        entry = {
            "seq": len(entries) + 1,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "actor": actor or "questioncraft-pipeline",
            "role": actor_role,
            "details": details,
            "prev_hash": entries[-1]["hash"] if entries else GENESIS,
        }
        entry["hash"] = _digest(entry)
        with open(_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return entry


def verify() -> dict[str, Any]:
    prev = GENESIS
    entries = read_all()
    for e in entries:
        if e.get("prev_hash") != prev or _digest(e) != e.get("hash"):
            return {"valid": False, "entries": len(entries), "broken_at": e.get("seq")}
        prev = e["hash"]
    return {"valid": True, "entries": len(entries), "head": prev[:12] if entries else None}
