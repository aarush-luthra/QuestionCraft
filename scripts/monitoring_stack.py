"""
scripts/monitoring_stack.py
===========================
Run the QuestionCraft observability stack natively on Windows / macOS / Linux, without Docker.

    python scripts/monitoring_stack.py all          # API + MLflow + TensorBoard + Prometheus + Grafana
    python scripts/monitoring_stack.py prometheus   # one service in the foreground
    python scripts/monitoring_stack.py grafana

Services and ports:
    api          http://127.0.0.1:8000/dashboard
    mlflow       http://127.0.0.1:5000
    tensorboard  http://127.0.0.1:6006
    prometheus   http://127.0.0.1:9090   (scrapes the API every 5 s)
    grafana      http://127.0.0.1:3000   (anonymous viewer; admin / questioncraft)

Set ``MLFLOW_HOST_PORT`` / ``GRAFANA_HOST_PORT`` if 5000 or 3000 is already taken (on macOS,
AirPlay Receiver holds 5000). Set them for the API too, so the dashboard links match.

Prometheus and Grafana binaries are looked up in ``QC_TOOLS_DIR`` (default: ../tools next to
the repository), e.g. tools/prometheus/prometheus.exe and tools/grafana-<version>/bin/grafana.exe.
Official downloads: https://prometheus.io/download/ and https://grafana.com/grafana/download
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(os.getenv("QC_TOOLS_DIR", ROOT.parent / "tools")).resolve()
EXE = ".exe" if os.name == "nt" else ""


def _port(var: str, default: int) -> str:
    return os.getenv(var) or str(default)


def _find(pattern: str, exe: str) -> Path | None:
    for d in sorted(TOOLS.glob(pattern), reverse=True):
        for cand in (d / exe, d / "bin" / exe):
            if cand.exists():
                return cand
    found = shutil.which(exe)
    return Path(found) if found else None


def cmd_api() -> tuple[list[str], dict]:
    return [sys.executable, str(ROOT / "scripts" / "serve.py"), "--port", "8000"], {}


def cmd_mlflow() -> tuple[list[str], dict]:
    db = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
    return [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        db,
        "--host",
        "127.0.0.1",
        "--port",
        _port("MLFLOW_HOST_PORT", 5000),
    ], {}


def cmd_tensorboard() -> tuple[list[str], dict]:
    logdir = ROOT / "reports" / "phase3" / "tensorboard"
    logdir.mkdir(parents=True, exist_ok=True)
    return [
        sys.executable,
        "-m",
        "tensorboard.main",
        "--logdir",
        str(logdir),
        "--host",
        "127.0.0.1",
        "--port",
        "6006",
    ], {}


def cmd_prometheus() -> tuple[list[str], dict]:
    exe = _find("prometheus*", f"prometheus{EXE}")
    if exe is None:
        raise SystemExit(
            f"prometheus{EXE} not found under {TOOLS}. Download it from https://prometheus.io/download/"
        )
    data = TOOLS / "prometheus-data"
    data.mkdir(parents=True, exist_ok=True)
    return [
        str(exe),
        f"--config.file={ROOT / 'monitoring' / 'local' / 'prometheus.yml'}",
        f"--storage.tsdb.path={data}",
        "--web.listen-address=127.0.0.1:9090",
    ], {}


def cmd_grafana() -> tuple[list[str], dict]:
    exe = _find("grafana*", f"grafana{EXE}")
    if exe is None:
        raise SystemExit(
            f"grafana{EXE} not found under {TOOLS}. Download it from https://grafana.com/grafana/download"
        )
    home = exe.parent.parent if exe.parent.name == "bin" else exe.parent
    dashboards = ROOT / "monitoring" / "grafana" / "dashboards"
    data = TOOLS / "grafana-data"
    data.mkdir(parents=True, exist_ok=True)
    env = {
        "GF_PATHS_PROVISIONING": str(ROOT / "monitoring" / "local" / "grafana-provisioning"),
        "GF_PATHS_DATA": str(data),
        "GF_PATHS_LOGS": str(data / "log"),
        "GF_SERVER_HTTP_ADDR": "127.0.0.1",
        "GF_SERVER_HTTP_PORT": _port("GRAFANA_HOST_PORT", 3000),
        "GF_SECURITY_ADMIN_USER": "admin",
        "GF_SECURITY_ADMIN_PASSWORD": "questioncraft",
        "GF_AUTH_ANONYMOUS_ENABLED": "true",  # local demo: dashboards open without a login
        "GF_AUTH_ANONYMOUS_ORG_ROLE": "Viewer",
        "GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH": str(dashboards / "questioncraft.json"),
        "GF_ANALYTICS_REPORTING_ENABLED": "false",  # no usage data sent to grafana.com
        "GF_ANALYTICS_CHECK_FOR_UPDATES": "false",
        "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES": "false",
        "QC_GRAFANA_DASHBOARDS": str(dashboards),
    }
    return [str(exe), "server", f"--homepath={home}"], env


SERVICES = {
    "api": cmd_api,
    "mlflow": cmd_mlflow,
    "tensorboard": cmd_tensorboard,
    "prometheus": cmd_prometheus,
    "grafana": cmd_grafana,
}


def spawn(name: str, foreground: bool) -> subprocess.Popen | None:
    args, extra = SERVICES[name]()
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1", **extra}
    if foreground:
        os.chdir(ROOT)
        raise SystemExit(subprocess.call(args, env=env, cwd=ROOT))
    print(f"  starting {name:<12} {' '.join(args[:2])} ...")
    return subprocess.Popen(args, env=env, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("service", choices=[*SERVICES, "all"])
    args = ap.parse_args()

    if args.service != "all":
        spawn(args.service, foreground=True)
        return

    procs = {}
    for name in SERVICES:
        try:
            procs[name] = spawn(name, foreground=False)
        except SystemExit as e:
            print(f"  skipping {name}: {e}")
    print("\n  Dashboard: http://127.0.0.1:8000/dashboard   (Ctrl+C stops everything)\n")
    try:
        while True:
            for name, p in list(procs.items()):
                if p.poll() is not None:
                    print(f"  {name} exited with code {p.returncode}")
                    procs.pop(name)
            if not procs:
                return
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
