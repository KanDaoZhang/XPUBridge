"""Fetch only the pinned history tip and materialize the manifest's source paths."""

import hashlib
import io
import os
import subprocess
import time
from pathlib import PurePosixPath


def git(root, *args, stdin=None):
    result = subprocess.run(
        ["git", "-c", "core.longpaths=true", "-c", "core.autocrlf=false", *args],
        cwd=root,
        input=stdin,
        capture_output=True,
        timeout=300,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if result.returncode:
        raise RuntimeError(f"git {args[0]} ({root.name}): {result.stderr.decode('utf-8', 'replace')}")
    return result.stdout


def pinned_tree(cache, target):
    root = cache / target["name"] / target["commit"]
    root.mkdir(parents=True, exist_ok=True)
    if not (root / ".git").exists():
        git(root, "init", "-q")
    git(root, "config", "remote.origin.url", target["url"])
    git(root, "config", "core.repositoryformatversion", "1")
    git(root, "config", "extensions.partialclone", "origin")
    git(root, "config", "remote.origin.promisor", "true")
    git(root, "config", "remote.origin.partialclonefilter", "blob:none")
    sha = target["commit"]
    try:
        present = git(root, "rev-parse", "--verify", "refs/bench/pin").decode().strip() == sha
    except RuntimeError:
        present = False
    if not present:
        for attempt in range(3):
            try:
                git(
                    root,
                    "fetch",
                    "--depth",
                    "1",
                    "--no-tags",
                    "--filter=blob:none",
                    "origin",
                    f"{sha}:refs/bench/pin",
                )
                break
            except (RuntimeError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if git(root, "rev-parse", "refs/bench/pin^{commit}").decode().strip() != sha:
        raise ValueError("commit mismatch")
    return root


def snapshot(cache, target, destination):
    root = pinned_tree(cache, target)
    selected = {}
    for path in target["paths"]:
        entries = git(root, "ls-tree", "-rz", "refs/bench/pin", "--", path).split(b"\0")
        found = False
        for entry in filter(None, entries):
            meta, name = entry.split(b"\t", 1)
            mode, _, oid = meta.split()
            rel = PurePosixPath(name.decode())
            if mode in (b"100644", b"100755") and rel.suffix.lower() in {".py", ".cu", ".cuh"}:
                selected[rel] = oid.decode()
                found = True
        if not found:
            raise ValueError(f"No source files in pinned path {path}")
    # Read Git blobs directly, bypassing Windows line endings and checkout filters.
    stream = io.BytesIO(
        git(root, "cat-file", "--batch", stdin="".join(f"{oid}\n" for oid in selected.values()).encode())
    )
    for path, oid in selected.items():
        actual, kind, size = stream.readline().split()
        data = stream.read(int(size))
        if actual.decode() != oid or kind != b"blob" or stream.read(1) != b"\n":
            raise ValueError(f"invalid Git object for {path}")
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
            raise ValueError(f"Git blob checksum mismatch: {path}")
        out = destination / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return len(selected)
