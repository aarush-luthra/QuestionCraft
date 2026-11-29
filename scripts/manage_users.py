"""
scripts/manage_users.py
=======================
Manage the Phase 3 dashboard users (configs/phase3_users.yaml, PBKDF2 hashes only).

    python scripts/manage_users.py --seed-demo                  # four demo users, random passwords
    python scripts/manage_users.py --add priya --role course-coordinator --name "Dr Priya"
    python scripts/manage_users.py --list
    python scripts/manage_users.py --remove priya

Demo passwords are written to configs/phase3_demo_logins.local.txt, which git ignores.
Roles: course-coordinator, hod, ml-engineer, question-setter.
"""

from __future__ import annotations

import argparse
import getpass
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.phase3.auth import ROLE_LABELS, hash_password, load_users, save_users  # noqa: E402

DEMO = {
    "coordinator": ("course-coordinator", "Course Coordinator (demo)"),
    "hod": ("hod", "Head of Department (demo)"),
    "mlengineer": ("ml-engineer", "ML Engineer (demo)"),
    "setter": ("question-setter", "Question Setter (demo)"),
}
LOGINS = ROOT / "configs" / "phase3_demo_logins.local.txt"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seed-demo", action="store_true")
    ap.add_argument("--add")
    ap.add_argument("--role", choices=sorted(ROLE_LABELS))
    ap.add_argument("--name", default="")
    ap.add_argument("--remove")
    ap.add_argument("--list", action="store_true")
    ap.add_argument(
        "--export",
        action="store_true",
        help="print the hashed users as YAML for a deployment secret (QC_PHASE3_USERS)",
    )
    args = ap.parse_args()
    users = load_users()

    if args.seed_demo:
        lines = [
            "# QuestionCraft demo logins (local only, git-ignored). Change them before a real deployment.\n"
        ]
        for username, (role, name) in DEMO.items():
            pw = secrets.token_urlsafe(9)
            users[username] = {"role": role, "name": name, "password_hash": hash_password(pw)}
            lines.append(f"{username:<12} {pw:<16} {ROLE_LABELS[role]}\n")
        save_users(users)
        LOGINS.write_text("".join(lines), encoding="utf-8")
        print(f"Seeded {len(DEMO)} demo users. Passwords are in {LOGINS.relative_to(ROOT)}")
    if args.add:
        if not args.role:
            ap.error("--add needs --role")
        pw = getpass.getpass(f"Password for {args.add}: ")
        if len(pw) < 8:
            ap.error("Use at least 8 characters.")
        users[args.add] = {
            "role": args.role,
            "name": args.name or args.add,
            "password_hash": hash_password(pw),
        }
        save_users(users)
        print(f"Saved {args.add} ({ROLE_LABELS[args.role]})")
    if args.remove:
        users.pop(args.remove, None)
        save_users(users)
        print(f"Removed {args.remove}")
    if args.export:
        import yaml

        print(yaml.safe_dump({"users": users}, sort_keys=True), end="")
        return
    if args.list or not any([args.seed_demo, args.add, args.remove]):
        for u, d in sorted(users.items()):
            print(f"{u:<14} {ROLE_LABELS.get(d['role'], d['role']):<20} {d.get('name', '')}")


if __name__ == "__main__":
    main()
