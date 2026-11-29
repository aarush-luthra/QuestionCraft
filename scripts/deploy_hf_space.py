"""
scripts/deploy_hf_space.py
==========================
Deploy QuestionCraft to a Hugging Face Docker Space (used by .github/workflows/cd.yml).

The Space builds the repository's own Dockerfile, so what runs there is the same image CI
smoke-tests. Only what the image needs is uploaded (no data, no MLflow DB, no local users).

    HF_TOKEN=... python scripts/deploy_hf_space.py --space <user>/questioncraft
    python scripts/deploy_hf_space.py --space <user>/questioncraft --dry-run   # list files only

Optional environment (set as GitHub secrets, copied to the Space as Space secrets):
    QC_PHASE3_USERS   hashed users YAML from `python scripts/manage_users.py --export`
    QC_AUTH_SECRET    session signing key (otherwise a new key is made on every restart)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INCLUDE = [
    "Dockerfile",
    ".dockerignore",
    "requirements-serving.txt",
    "src/**",
    "configs/*.yaml",
    "scripts/**",
    "models/*.pkl",
    "reports/phase2/*.json",
]
EXCLUDE = [
    "**/__pycache__/**",
    "**/*.pyc",
    "configs/phase3_users.yaml",  # users come from the QC_PHASE3_USERS secret instead
    "configs/*.local.txt",
]

SPACE_README = """---
title: QuestionCraft
emoji: 📝
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
short_description: AI254TA MLOps · drift, versioning, governed CIE/SEE papers
---

# QuestionCraft · Phase 3

Deployed automatically from GitHub by `.github/workflows/cd.yml` ({ref}).
Open `/dashboard` for the MLOps dashboard and `/docs` for the API.
"""


def files_to_upload() -> list[Path]:
    import fnmatch

    out = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if any(fnmatch.fnmatch(rel, pat) for pat in INCLUDE) and not any(
            fnmatch.fnmatch(rel, pat) for pat in EXCLUDE
        ):
            out.append(p)
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--space", required=True, help="Space id, e.g. username/questioncraft")
    ap.add_argument("--ref", default=os.getenv("GITHUB_SHA", "local")[:7])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = files_to_upload()
    missing = [f for f in ("Dockerfile", "models") if not (ROOT / f).exists()]
    if not any(f.match("models/*.pkl") for f in files):
        missing.append("models/*.pkl (run scripts/seed_demo_artifacts.py first)")
    print(f"{len(files)} files for Space {args.space}")
    if missing:
        sys.exit(f"Missing: {', '.join(missing)}")
    if args.dry_run:
        for f in files:
            print("  ", f.relative_to(ROOT).as_posix())
        return

    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set.")
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    for name in ("QC_PHASE3_USERS", "QC_AUTH_SECRET"):
        if os.getenv(name):
            api.add_space_secret(args.space, name, os.environ[name])
            print(f"Set Space secret {name}")
    ops = [
        CommitOperationAdd(path_in_repo=f.relative_to(ROOT).as_posix(), path_or_fileobj=str(f))
        for f in files
    ]
    ops.append(
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=SPACE_README.format(ref=args.ref).encode("utf-8"),
        )
    )
    api.create_commit(
        repo_id=args.space,
        repo_type="space",
        operations=ops,
        commit_message=f"Deploy QuestionCraft {args.ref}",
    )
    print(f"Deployed {args.ref} to https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
