"""Bootstrap the local console, then serve the UI and API on one port."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONT = ROOT / "web/frontend"
RUNTIME = ROOT / ".npu-port-web"
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*command, cwd=ROOT):
    subprocess.run(command, cwd=cwd, check=True)


def digest(files):
    checksum = hashlib.sha256()
    for path in sorted(files):
        checksum.update(str(path.relative_to(ROOT)).encode())
        checksum.update(path.read_bytes())
    return checksum.hexdigest()


def prepare():
    temp = RUNTIME / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        TMPDIR=str(temp),
        TEMP=str(temp),
        TMP=str(temp),
        PIP_CACHE_DIR=str(RUNTIME / "pip-cache"),
        npm_config_cache=str(RUNTIME / "npm-cache"),
    )
    if not PYTHON.is_file():
        run(sys.executable, "-m", "venv", VENV)
    requirements = ROOT / "web/backend/requirements.txt"
    backend = digest([requirements, ROOT / "pyproject.toml"])
    stamp = VENV / ".console-deps"
    if not stamp.exists() or stamp.read_text() != backend:
        run(PYTHON, "-m", "pip", "install", "-e", ".", "-r", requirements)
        stamp.write_text(backend)
    inputs = [p for sub in ("src", "public") for p in (FRONT / sub).rglob("*") if p.is_file()]
    inputs.extend(p for p in FRONT.iterdir() if p.is_file())
    frontend = digest(inputs)
    stamp = FRONT / "dist/.console-build"
    if not stamp.exists() or stamp.read_text() != frontend:
        npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
        if not npm:
            raise SystemExit("Install Node.js (20.19+ or 22.12+) with npm for the initial web build.")
        run(npm, "ci", "--no-audit", "--no-fund", cwd=FRONT)
        run(npm, "run", "typecheck", cwd=FRONT)
        run(npm, "run", "build", cwd=FRONT)
        stamp.write_text(frontend)


if __name__ == "__main__":
    prepare()
    host = os.getenv("PORT_HOST", "127.0.0.1")
    port = os.getenv("PORT_WEB_PORT", "8000")
    print(f"NPU Port console: http://{host}:{port}", flush=True)
    run(PYTHON, "-m", "uvicorn", "web.backend.app:app", "--host", host, "--port", port)
