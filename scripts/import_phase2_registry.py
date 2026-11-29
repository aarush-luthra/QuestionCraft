"""
scripts/import_phase2_registry.py
=================================
Restore the exact Phase 2 MLflow registry (difficulty, Bloom's, CT: v1 Production, v2 Staging)
from reports/phase2/model_registry.json into mlflow.db, next to the Phase 3 model.

    python scripts/import_phase2_registry.py          # idempotent
    python scripts/import_phase2_registry.py --force  # rebuild the three Phase 2 models only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from src.registry.phase2_import import import_registry  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tracking-uri", default="sqlite:///" + (ROOT / "mlflow.db").as_posix())
    args = ap.parse_args()
    print(json.dumps(import_registry(args.tracking_uri, force=args.force), indent=2))


if __name__ == "__main__":
    main()
