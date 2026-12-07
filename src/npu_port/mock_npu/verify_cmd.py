"""Run a caller-supplied verification command with the mock in its Python processes."""

import atexit
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path


def bootstrap():
    # Loaded by sitecustomize in the command's own interpreter, including pytest workers.
    directory = Path(os.environ["NPU_PORT_VERIFY_MARKERS"])
    marker = directory / str(os.getpid())
    try:
        from npu_port.backends import registry

        context = registry.get(os.environ["NPU_PORT_VERIFY_TARGET"]).mock()
        state = context.__enter__()
        marker.write_text('{"status":"started"}', encoding="utf-8")

        def finish():
            marker.write_text(
                json.dumps({"status": "finished", "violations": state.violations}), encoding="utf-8"
            )
            context.__exit__(None, None, None)

        atexit.register(finish)
    except BaseException:
        traceback.print_exc()
        os._exit(86)


def verify_command(command: str, cwd: Path, timeout: int = 180, *, target: str = "ascend") -> dict:
    with tempfile.TemporaryDirectory(prefix="npu-port-verify-") as temp:
        hooks = Path(temp)
        markers = hooks / "markers"
        markers.mkdir()
        (hooks / "sitecustomize.py").write_text(
            "from npu_port.mock_npu.verify_cmd import bootstrap\nbootstrap()\n", encoding="utf-8"
        )
        env = os.environ.copy()
        env.update(
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            PYTHONDONTWRITEBYTECODE="1",
            NPU_PORT_VERIFY_TARGET=target,
            NPU_PORT_VERIFY_MARKERS=str(markers),
        )
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            (
                str(hooks),
                str(cwd / "src"),
                str(cwd),
                str(Path(__file__).resolve().parents[2]),
                env.get("PYTHONPATH", ""),
            )
        )
        # A venv using system site-packages can import pytest without having its console launcher.
        if match := re.match(r"^\s*(?:pytest|py\.test)(?=\s|$)", command):
            exe = (
                subprocess.list2cmdline([sys.executable]) if os.name == "nt" else shlex.quote(sys.executable)
            )
            command = exe + " -m pytest" + command[match.end() :]
        # Only the CLI user's command reaches the shell. Backends return Python source.
        result = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        output = result.stdout[-12000:]
        receipts = [json.loads(p.read_text("utf-8")) for p in markers.iterdir()]
        violations = [v for r in receipts for v in r.get("violations", [])]
        if (
            result.returncode
            or violations
            or not receipts
            or any(r["status"] != "finished" for r in receipts)
        ):
            reason = ", ".join(violations) or (
                f"exit={result.returncode}" if result.returncode else "no completed Python Mock NPU process"
            )
            raise ValueError(f"verify-cmd: {reason}\n{output}")
        return {"returncode": result.returncode, "python_processes": len(receipts), "output": output}
