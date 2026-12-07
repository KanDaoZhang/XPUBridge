"""Child interpreter entry point. Script import paths and pytest state stay isolated."""

import os
import runpy
import sys
import traceback
from pathlib import Path

from ..backends import registry
from .shim import NPUMigrationError


def main(target: str, force_pytest: bool = False, backend: str = "ascend") -> int:
    filename, sep, node_id = target.partition("::")
    path = Path(filename).resolve()
    if not path.exists():
        print(f"VERIFY FAIL · 目标不存在：{path}", file=sys.stderr)
        return 2
    pytest_target = force_pytest or sep or path.is_dir() or path.match("test_*.py") or path.match("*_test.py")
    try:
        with registry.get(backend).mock() as state:
            if pytest_target:
                import pytest

                previous = Path.cwd()
                # Pytest walks up to the common ancestor of the invocation path and
                # the selected test. External projects can be on a different drive.
                try:
                    if not path.is_relative_to(previous):
                        os.chdir(path if path.is_dir() else path.parent)
                    code = int(pytest.main(["-q", str(path) + sep + node_id]))
                finally:
                    os.chdir(previous)
            else:
                sys.path.insert(0, str(path.parent))
                sys.argv = [str(path)]
                try:
                    runpy.run_path(str(path), run_name="__main__")
                    code = 0
                except SystemExit as exc:
                    if exc.code is not None and not isinstance(exc.code, int):
                        print(exc.code, file=sys.stderr)
                    code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
            if state.violations:
                raise NPUMigrationError(", ".join(dict.fromkeys(state.violations)))
            if code:
                print(f"VERIFY FAIL · {path.name}（退出码 {code}）", file=sys.stderr)
                return code
    except ModuleNotFoundError as exc:
        if exc.name in {"pytest", "torch"}:
            print('VERIFY FAIL · 运行时验证需要 python -m pip install "npu-port[verify]"', file=sys.stderr)
        else:
            traceback.print_exception(type(exc), exc, exc.__traceback__)
        return 1
    except Exception as exc:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        print(f"VERIFY FAIL · {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"VERIFY PASS · {path.name} · Mock {backend} / CPU")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--pytest", action="store_true")
    parser.add_argument("--target", choices=registry.names(), default="ascend")
    args = parser.parse_args()
    raise SystemExit(main(args.path, args.pytest, args.target))
