import os
import stat
from collections.abc import Callable, Iterator
from pathlib import Path

SKIPPED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    ".tox",
    ".nox",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
}


MAX_SOURCE_BYTES = 4 * 1024 * 1024


def check_size(path: Path) -> None:
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError(f"{path.name} 超过单文件解析上限 {MAX_SOURCE_BYTES} 字节")


def linked(path: Path) -> bool:
    if path.is_symlink():
        return True
    mount_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    return (
        os.name == "nt"
        and mount_tag is not None
        and getattr(path.lstat(), "st_reparse_tag", None) == mount_tag
    )


def project_files(
    root: Path, onerror: Callable[[OSError], None], exclude: Path | None = None, include_dirs: bool = False
) -> Iterator[Path]:
    for current, dirs, files in os.walk(root, onerror=onerror, followlinks=False):
        folder = Path(current)
        keep = []
        for name in sorted(dirs):
            path = folder / name
            try:
                if (
                    name not in SKIPPED_DIRS
                    and not name.startswith(".npu-port-")
                    and path != exclude
                    and not linked(path)
                    and not (path / "pyvenv.cfg").is_file()
                ):
                    keep.append(name)
                    if include_dirs:
                        yield path
            except OSError as exc:
                onerror(exc)
        dirs[:] = keep
        for name in sorted(files):
            path = folder / name
            try:
                if not linked(path) and path.is_file():
                    yield path
            except OSError as exc:
                onerror(exc)
