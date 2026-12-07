import difflib
import filecmp
import io
import os
import shutil
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import libcst as cst

from ..backends import registry
from ..rules import RuleBook
from ..scanner.files import check_size, linked, project_files


@dataclass
class Change:
    before: bytes
    after: bytes

    def diff(self, path: str) -> Iterator[str]:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(self.before).readline)
        old = self.before.decode(encoding).splitlines(keepends=True)
        new = self.after.decode(encoding).splitlines(keepends=True)
        for line in difflib.unified_diff(old, new, fromfile=f"a/{path}", tofile=f"b/{path}"):
            yield line.rstrip("\r\n")
            if not line.endswith(("\r", "\n")):
                yield r"\ No newline at end of file"


def plan(
    root: Path, output: Path | None, rules: RuleBook, *, skipped: list[str] | None = None
) -> tuple[list[Path], dict[Path, Change]]:
    if output == root or (output is not None and output in root.parents):
        raise ValueError("副本目录应独立于输入根目录，且不能是其祖先。")

    def fail(exc):
        raise exc

    files = list(project_files(root, fail, exclude=output, include_dirs=output is not None))
    changes = {}
    transform = registry.get(rules.target).transform
    for path in files:
        if path.suffix.lower() == ".py" and path.is_file():
            try:
                check_size(path)
                before = path.read_bytes()
            except (ValueError, OSError) as exc:
                if skipped is None:
                    raise
                skipped.append(f"{path}: {exc}")
                continue
            try:
                after = transform(before, path.relative_to(root).as_posix(), rules)
            except (SyntaxError, UnicodeError, LookupError, RecursionError, cst.ParserSyntaxError) as exc:
                if skipped is not None:
                    skipped.append(f"{path}: {exc}")
                    continue
                raise ValueError(f"{path}: {exc}") from exc
            except (ValueError, cst.CSTValidationError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            if before != after:
                if transform(after, path.relative_to(root).as_posix(), rules) != after:
                    raise ValueError(f"{path}: 迁移未达到幂等，已取消写入")
                changes[path] = Change(before, after)
    return files, changes


def _io_path(path):
    # Staging a deep Windows checkout may otherwise exceed legacy MAX_PATH.
    name = str(path)
    if os.name != "nt" or name.startswith("\\\\?\\"):
        return path
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def publish(root, output, files, changes):
    destination = _io_path(output or root)
    if output is None and not changes:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent if output else destination, prefix=".npu-port-") as temp:
        stage = Path(temp) / "new"
        stage.mkdir()
        prepared = []
        directories = []
        for source in files if output is not None else changes:
            rel = source.relative_to(root)
            dest = destination / rel
            check = dest
            while check != destination:
                if (check.exists() and linked(check)) or check.is_symlink():
                    raise ValueError(f"输出路径含链接：{check}")
                check = check.parent
            change = changes.get(source)
            if linked(source):
                raise ValueError(f"源路径已变为链接：{source}")
            source = _io_path(source)
            if source.is_dir():
                if dest.exists() and not dest.is_dir():
                    raise ValueError(f"输出目录路径被文件占用：{dest}")
                (stage / rel).mkdir(parents=True, exist_ok=True)
                directories.append(dest)
                continue
            if change and source.read_bytes() != change.before:
                raise ValueError(f"源文件在预览后发生变化：{source}")
            if dest.exists() and not dest.is_file():
                raise ValueError(f"输出文件路径被目录占用：{dest}")
            if output and dest.exists():
                if change and dest.read_bytes() == change.after:
                    continue
                if not change and filecmp.cmp(source, dest, shallow=False):
                    continue
            staged = stage / rel
            staged.parent.mkdir(parents=True, exist_ok=True)
            if change:
                staged.write_bytes(change.after)
                shutil.copymode(source, staged)
            else:
                shutil.copy2(source, staged)
            prepared.append((staged, dest, rel, change))
        if not destination.exists():
            stage.replace(destination)
            return
        committed = []
        created_dirs = []
        try:
            for directory in directories:
                if not directory.exists():
                    directory.mkdir()
                    created_dirs.append(directory)
            for staged, dest, rel, change in prepared:
                dest.parent.mkdir(parents=True, exist_ok=True)
                backup = None
                if dest.exists():
                    backup = Path(temp) / "old" / rel
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dest, backup)
                if output is None and dest.read_bytes() != change.before:
                    raise ValueError(f"源文件在提交前发生变化：{dest}")
                staged.replace(dest)
                committed.append((dest, backup))
        except BaseException:
            for dest, backup in reversed(committed):
                if backup is None:
                    dest.unlink()
                else:
                    backup.replace(dest)
            for directory in reversed(created_dirs):
                directory.rmdir()
            raise
