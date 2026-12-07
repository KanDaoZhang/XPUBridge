"""Read immutable blobs. No worktree files or target Python modules are loaded."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..scanner.files import MAX_SOURCE_BYTES


def git(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.decode("utf-8", "replace").strip() or "Git command failed")
    return proc.stdout


def revision(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", value):
        raise ValueError("Expected a full Git commit SHA")
    return value


@dataclass(frozen=True)
class Change:
    path: str
    old_path: str
    before: str | None
    after: str


def changes(repo: Path, base: str, head: str):
    raw = git(
        repo,
        "diff",
        "--raw",
        "--no-abbrev",
        "--no-ext-diff",
        "-z",
        "-M",
        revision(base),
        revision(head),
        "--",
    )
    fields = iter(raw.split(b"\0"))
    for header in fields:
        if not header:
            break
        old_mode, new_mode, old_oid, new_oid, status = header[1:].decode("ascii").split()
        old_name = next(fields)
        name = next(fields) if status.startswith(("R", "C")) else old_name
        if new_mode not in ("100644", "100755") or not name.endswith(b".py"):
            continue
        path = name.decode("utf-8")
        old_path = old_name.decode("utf-8")
        before = old_oid if old_name.endswith(b".py") and old_mode in ("100644", "100755") else None
        if before != new_oid:
            yield Change(path, old_path, before, new_oid)


def blob(repo: Path, oid: str) -> bytes:
    if int(git(repo, "cat-file", "-s", oid)) > MAX_SOURCE_BYTES:
        raise ValueError(f"Python source exceeds {MAX_SOURCE_BYTES} bytes")
    return git(repo, "cat-file", "blob", oid)


@dataclass(frozen=True)
class Hunk:
    old: range
    new: range


HEADER = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: |$)", re.MULTILINE)


def hunks(repo: Path, change: Change, source: bytes) -> list[Hunk]:
    if change.before is None:
        lines = source.count(b"\n") + int(bool(source) and not source.endswith(b"\n"))
        return [Hunk(range(0), range(1, lines + 1))]
    patch = git(
        repo,
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--text",
        "-U0",
        "--inter-hunk-context=0",
        change.before,
        change.after,
    )
    result = []
    for match in HEADER.finditer(patch):
        old, old_count, new, new_count = (int(n) if n is not None else 1 for n in match.groups())
        result.append(Hunk(range(old, old + old_count), range(new, new + new_count)))
    return result
