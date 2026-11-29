"""
src/phase3/corpus.py
====================
Loads the real RVCE question papers (AI254TA MLOps + HS251TA POME) straight from the
transcription scripts, so Phase 3 runs without the DVC remote, and computes the
per-question features the drift monitor watches.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
_WORD = re.compile(r"[A-Za-z]+")


_CFG_CACHE: dict[str, Any] = {}


def load_config() -> dict:
    """Phase 3 config, re-read only when the YAML file changes."""
    path = ROOT / "configs" / "phase3_config.yaml"
    mtime = path.stat().st_mtime_ns
    if _CFG_CACHE.get("mtime") != mtime:
        with open(path, encoding="utf-8") as f:
            _CFG_CACHE.update(mtime=mtime, cfg=yaml.safe_load(f))
    cfg = _CFG_CACHE["cfg"]
    # Environment overrides (tests and containers point these at isolated locations).
    if os.getenv("QC_PHASE3_STATE_DIR"):
        cfg["state_dir"] = os.environ["QC_PHASE3_STATE_DIR"]
    if os.getenv("QC_PHASE3_MLFLOW_URI"):
        cfg["mlflow_tracking_uri"] = os.environ["QC_PHASE3_MLFLOW_URI"]
    elif os.getenv("MLFLOW_TRACKING_URI", "").startswith("http"):
        cfg["mlflow_tracking_uri"] = os.environ["MLFLOW_TRACKING_URI"]  # docker compose server
    return cfg


def state_dir() -> Path:
    d = ROOT / load_config()["state_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@lru_cache(maxsize=1)
def past_papers() -> list[dict[str, Any]]:
    """Every transcribed RVCE question (AI254TA + HS251TA) with paper-printed BT/CO."""
    rows: list[dict[str, Any]] = []
    for script, subject in (
        ("build_mlops_qp.py", "AI254TA"),
        ("build_pome_qp.py", "HS251TA"),
    ):
        mod = _load_module(ROOT / "scripts" / "data_import" / script)
        for q in mod.build()["questions"]:
            rows.append(
                {
                    "id": q["id"],
                    "subject": subject,
                    "batch": str(q.get("batch") or ""),
                    "exam": q.get("exam", ""),
                    "question": q["question"],
                    "marks": q.get("marks"),
                    "blooms_level": q.get("blooms_level"),
                    "course_outcome": q.get("course_outcome"),
                }
            )
    return rows


def mlops_past_questions() -> list[dict[str, Any]]:
    return [r for r in past_papers() if r["subject"] == "AI254TA"]


def labelled_pool() -> list[dict[str, Any]]:
    """Questions whose paper prints a Bloom's level (the supervised training pool)."""
    labels = set(load_config()["model"]["labels"])
    return [r for r in past_papers() if r["blooms_level"] in labels]


@lru_cache(maxsize=1)
def foreign_domain_questions() -> list[dict[str, Any]]:
    """Data-structures questions (a different course) used to inject domain drift.

    Parsed with ``ast`` because seed_demo_artifacts.py trains models at import time.
    """
    src = (ROOT / "scripts" / "seed_demo_artifacts.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "RVCE_QUESTIONS":
            items = ast.literal_eval(node.value)
            return [
                {"question": it["question"], "blooms_level": it["blooms"], "subject": "DS"}
                for it in items
            ]
    return []


def data_hash(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        [(r["question"], r.get("blooms_level")) for r in rows], ensure_ascii=False
    ).encode("utf-8")
    return hashlib.md5(payload).hexdigest()


# ── Features watched by the drift monitor ─────────────────────────────────────


_VOWELS = re.compile(r"[aeiouy]+")


def _syllables(word: str) -> int:
    w = word.lower()
    n = len(_VOWELS.findall(w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def _reading_ease(text: str) -> float:
    """Flesch reading ease. In-house: textstat costs ~0.2 s per call on Windows."""
    words = _WORD.findall(text)
    if not words:
        return 0.0
    sentences = max(1, len(re.findall(r"[.?!]+", text)))
    syl = sum(_syllables(w) for w in words)
    return 206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syl / len(words))


def text_features(text: str, vocab: set[str] | None = None) -> dict[str, float]:
    words = _WORD.findall(text)
    n_chars = max(1, len(text))
    n_words = max(1, len(words))
    sentences = max(1, len(re.findall(r"[.?!]+", text)))
    lower = [w.lower() for w in words]
    oov = 0.0
    if vocab is not None and lower:
        oov = sum(w not in vocab for w in lower) / len(lower)
    return {
        "word_count": float(len(words)),
        "char_count": float(len(text)),
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "sentence_count": float(sentences),
        "digit_ratio": sum(c.isdigit() for c in text) / n_chars,
        "upper_ratio": sum(c.isupper() for c in text) / n_chars,
        "non_alpha_ratio": sum(not (c.isalnum() or c.isspace()) for c in text) / n_chars,
        "reading_ease": _reading_ease(text),
        "oov_rate": oov,
        "_n_words": float(n_words),
    }


def vocabulary(texts: list[str]) -> set[str]:
    return {w.lower() for t in texts for w in _WORD.findall(t)}
