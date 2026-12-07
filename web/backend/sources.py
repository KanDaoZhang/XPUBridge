"""Make a private snapshot for static analysis. No code from a project is run."""

import ipaddress
import ntpath
import os
import shutil
import socket
import stat
import subprocess
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit
from zipfile import ZipFile

from npu_port.scanner.files import SKIPPED_DIRS, project_files

MAX_ARCHIVE = 96 * 1024 * 1024
MAX_FILES = 15000
MAX_TOTAL = 256 * 1024 * 1024
PUBLIC_FORGES = {"github.com", "gitlab.com", "bitbucket.org"}
PROXY_DNS_RANGE = ipaddress.ip_network("198.18.0.0/15")


def local_project(value: str, allowed: Path) -> Path:
    if not value.strip():
        raise ValueError("Enter a project directory.")
    root = (allowed / value).resolve()
    if not root.is_relative_to(allowed) or not root.is_dir():
        raise ValueError("Choose an existing directory inside the configured source root.")
    if any(part in SKIPPED_DIRS or part.startswith(".npu-port-") for part in root.relative_to(allowed).parts):
        raise ValueError("Choose a source directory outside runtime and version-control folders.")
    return root


def copy_project(root: Path, dest: Path, jobs: Path):
    def fail(error):
        raise error

    size = 0
    for count, path in enumerate(project_files(root, fail, exclude=jobs, include_dirs=True), 1):
        target = dest / path.relative_to(root)
        if path.is_file():
            size += path.stat().st_size
        if count > MAX_FILES or size > MAX_TOTAL:
            raise ValueError("Project exceeds the 15,000 entry or 256 MiB snapshot limit.")
        if path.is_dir():
            target.mkdir()
        else:
            shutil.copy2(path, target)


def unpack(archive: Path, dest: Path):
    reserved = getattr(ntpath, "isreserved", lambda name: PureWindowsPath(name).is_reserved())
    with ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if len(entries) > MAX_FILES or sum(e.file_size for e in entries) > MAX_TOTAL:
            raise ValueError("ZIP exceeds the 15,000 entry or 256 MiB snapshot limit.")
        seen = set()
        for entry in entries:
            raw = entry.filename
            parts = PurePosixPath(raw).parts
            mode = entry.external_attr >> 16
            if (
                not parts
                or "\\" in raw
                or raw.startswith("/")
                or ".." in parts
                or any(
                    ":" in p
                    or p.endswith((".", " "))
                    or reserved(p)
                    or any(ord(c) < 32 or c in '<>"|?*' for c in p)
                    for p in parts
                )
                or stat.S_IFMT(mode) not in (0, stat.S_IFDIR, stat.S_IFREG)
            ):
                raise ValueError("ZIP contains an unsafe path or a linked/special entry.")
            if any(p in SKIPPED_DIRS or p.startswith(".npu-port-") for p in parts):
                continue
            rel = "/".join(parts).casefold()
            if rel in seen:
                raise ValueError("ZIP contains duplicate paths.")
            seen.add(rel)
            target = dest.joinpath(*parts)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
                if mode & 0o111:
                    target.chmod(0o755)


def public_url(url: str):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.port not in (None, 443)
        or not parsed.path.strip("/")
        or "\\" in url
        or any(ord(c) < 33 for c in url)
    ):
        raise ValueError("Enter a public HTTPS Git URL without credentials.")
    return parsed


def clone_project(url: str, temp: Path, dest: Path):
    host = public_url(url).hostname
    addresses = [
        ipaddress.ip_address(row[4][0]) for row in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    ]
    # Some local HTTPS gateways answer DNS with benchmarking-range addresses.
    # Only accept those for exact public forge names; TLS still verifies the named host.
    if not addresses or any(
        not ip.is_global and not (host in PUBLIC_FORGES and ip in PROXY_DNS_RANGE) for ip in addresses
    ):
        raise ValueError("The Git host must resolve to public addresses.")
    address = next((str(ip) for ip in addresses if ip.version == 4), f"[{addresses[0]}]")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        GIT_ALLOW_PROTOCOL="https",
        GIT_LFS_SKIP_SMUDGE="1",
    )
    repo = temp / "git"
    opts = [
        "git",
        "-c",
        "credential.helper=",
        "-c",
        "http.proxy=",
        "-c",
        "http.followRedirects=false",
        "-c",
        f"http.curloptResolve={host}:443:{address}",
    ]
    subprocess.run(
        [*opts, "clone", "--bare", "--depth=1", "--single-branch", "--no-tags", "--", url, str(repo)],
        env=env,
        cwd=temp,
        timeout=120,
        capture_output=True,
        check=True,
    )
    archive = temp / "checkout.zip"
    subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=zip", "-o", str(archive), "HEAD"],
        env=env,
        timeout=60,
        capture_output=True,
        check=True,
    )
    unpack(archive, dest)
