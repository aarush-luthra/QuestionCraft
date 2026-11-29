"""
scripts/serve.py
================
Start the QuestionCraft API + Phase 3 dashboard from any working directory.

    python scripts/serve.py            # http://127.0.0.1:8000/dashboard
    python scripts/serve.py --port 8080 --host 0.0.0.0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    os.chdir(ROOT)  # configs/, models/ and mlflow.db are resolved relative to the repo root
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    import uvicorn

    uvicorn.run("src.serving.app:app", host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
