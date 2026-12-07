import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from npu_port.ci.review import inspect


@pytest.fixture
def history(tmp_path):
    repo = tmp_path / "sources"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args]).decode().strip()

    git("init", "-q")
    git("config", "user.name", "CI fixture")
    git("config", "user.email", "ci@example.test")
    git("config", "core.autocrlf", "false")

    def commit(files):
        for path, body in files.items():
            dest = repo / path
            if body is None:
                dest.unlink()
            else:
                dest.write_bytes(body.encode())
        git("add", "-A")
        git("commit", "--allow-empty", "-qm", "snapshot")
        return git("rev-parse", "HEAD")

    return repo, commit


@pytest.fixture
def snapshots(history):
    repo, commit = history
    original = (
        "import torch\nimport torch_npu\nlegacy = torch.cuda.is_available()\n"
        "# space for the first change\none = 1\ntwo = 2\nthree = 3\nfour = 4\nfive = 5\n"
        "# This block remains intact across the rename, providing enough common content\n"
        "# for Git's default similarity threshold even though the patch adds new imports.\n"
    )
    base = commit(
        {
            "original name.py": original,
            "untouched.py": "broken(\n",
            "gone.py": "x.cuda()\n",
            "note.txt": "x\n",
        }
    )
    changed = (
        original.replace("available()", "available()  # pre-existing").replace(
            "one = 1", "one = tensor.cuda()"
        )
        + "for x in batch:\n    print(x.item())\nimport flash_attn\n"
    )
    head = commit(
        {
            "original name.py": None,
            "模型 file.py": changed,
            "gone.py": None,
            "note.txt": "x.cuda()",
            "new.py": "import torch\nok = torch.cuda.is_available()\n",
        }
    )
    (repo / "new.py").write_text("raise RuntimeError('wrong snapshot')\n")
    return repo, base, head


@pytest.fixture
def forge():
    routes, calls = {}, []

    class Handler(BaseHTTPRequestHandler):
        def dispatch(self):
            length = int(self.headers.get("content-length", 0))
            data = json.loads(self.rfile.read(length)) if length else None
            calls.append((self.command, self.path, data, self.headers))
            code, answer = routes.get((self.command, self.path), (404, {"error": "unexpected request"}))
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

        do_GET = do_POST = do_PUT = do_PATCH = dispatch

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", routes, calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run_bot(module, repo, env, *args):
    return subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-m", "npu_port.ci." + module, "--repo", str(repo), *args],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1", **env},
        timeout=60,
    )


def github(tmp_path, repo, head, base, url, *, fork=False):
    pr = {
        "head": {"sha": head, "repo": {"full_name": "fork/model" if fork else "org/model"}},
        "base": {"sha": base, "repo": {"full_name": "org/model"}},
    }
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"number": 7, "pull_request": pr}))
    env = {
        "GITHUB_EVENT_PATH": str(event),
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "GITHUB_API_URL": url,
        "GITHUB_TOKEN": "fixture",
        "GITHUB_REPOSITORY": "org/model",
    }
    return pr, lambda *args: run_bot("github.ci_bot", repo, env, *args)


def test_github_posts_summary_and_applicable_review_on_exact_head(tmp_path, snapshots, forge):
    repo, base, head = snapshots
    url, routes, calls = forge
    pr, run = github(tmp_path, repo, head, base, url)
    repo_api = "/repos/org/model"
    pull = repo_api + "/pulls/7"
    notes = repo_api + "/issues/7/comments"
    page = "?per_page=100&page=1"
    routes.update(
        {
            ("GET", pull): (200, pr),
            ("GET", notes + page): (200, []),
            ("GET", pull + "/reviews" + page): (200, []),
            ("POST", notes): (201, {"id": 42}),
            ("POST", pull + "/reviews"): (200, {"id": 43}),
        }
    )
    proc = run("--fail-on-l1")
    assert proc.returncode == 1, proc.stderr
    summary = (tmp_path / "summary.md").read_text("utf-8")
    assert "| 2 | 1 | 1 | 1 |" in summary
    assert "audit.host_sync" in summary and "模型 file.py:5" in summary
    assert "legacy" not in summary and "gone.py" not in summary and "Incomplete" not in summary
    posts = [body for method, _, body, headers in calls if method == "POST"]
    assert posts[0]["body"].endswith(summary.rstrip())
    review = posts[1]
    assert review["commit_id"] == head and review["event"] == "COMMENT"
    assert all(headers["Authorization"] == "Bearer fixture" for *_, headers in calls)
    comments = {c["path"]: c for c in review["comments"]}
    assert comments["模型 file.py"] == {
        "path": "模型 file.py",
        "line": 5,
        "side": "RIGHT",
        "body": "```suggestion\none = tensor.npu()\n```",
    }
    case = comments["new.py"]
    assert (case["start_side"], case["start_line"], case["side"], case["line"]) == ("RIGHT", 1, "RIGHT", 2)
    code = "\n".join(case["body"].splitlines()[1:-1])
    assert "import torch_npu" in code and "torch.npu.is_available()" in code
    compile(code, "new.py", "exec")

    # A rerun updates only its own summary, including past the first page, and reuses the same review.
    calls.clear()
    other = {"user": {"login": "contributor"}, "body": posts[0]["body"], "id": 31}
    own = {"user": {"login": "github-actions[bot]"}, "body": "<!-- npu-port:ascend -->\nold", "id": 42}
    routes.update(
        {
            ("GET", notes + page): (200, [other] * 100),
            ("GET", notes + "?per_page=100&page=2"): (200, [own]),
            ("PATCH", repo_api + "/issues/comments/42"): (200, {}),
            ("GET", pull + "/reviews" + page): (200, [{**own, "body": review["body"]}]),
        }
    )
    assert run().returncode == 0
    assert [method for method, *_ in calls if method != "GET"] == ["PATCH"]


@pytest.mark.parametrize("mode,expected", [("clean", 0), ("syntax", 2), ("fork", 1)])
def test_summary_only_status_and_no_network(history, tmp_path, forge, mode, expected):
    repo, commit = history
    base = commit({"m.py": "legacy = x.cuda()\n"})
    head = commit(
        {
            "m.py": {
                "clean": "legacy = x.cuda() # explanation\n",
                "fork": "legacy = x.cuda()\ny = z.cuda()\n",
                "syntax": "def bad(\n",
            }[mode]
        }
    )
    url, _, calls = forge
    _, run = github(tmp_path, repo, head, base, url, fork=mode == "fork")
    proc = run("--fail-on-l1", *([] if mode == "fork" else ["--no-comment"]))
    assert proc.returncode == expected, proc.stderr
    assert ("Incomplete scan" in proc.stdout) == (mode == "syntax")
    assert calls == []


def test_uses_merge_base_and_refuses_stale_head(history, tmp_path, forge):
    repo, commit = history
    common = commit({"core.py": "legacy = t.cuda()\n"})
    base = commit({"main.py": "x = 42\n"})
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", common], check=True)
    head = commit({"pr.py": "x = t.cuda()\n"})
    url, routes, calls = forge
    pr, run = github(tmp_path, repo, head, base, url)
    pr["head"]["sha"] = common
    routes["GET", "/repos/org/model/pulls/7"] = (200, pr)
    result = run("--fail-on-l1")
    assert result.returncode == 2 and "revisions changed" in result.stderr
    assert "1 changed Python file" in result.stdout
    assert all(method == "GET" for method, *_ in calls)


def test_gitlab_merged_results_codequality_and_note_on_gate_failure(snapshots, tmp_path, forge):
    repo, base, head = snapshots
    url, routes, calls = forge
    mr = "/api/v4/projects/81/merge_requests/7"
    notes = mr + "/notes"
    routes.update(
        {
            ("GET", mr): (200, {"sha": head}),
            ("GET", "/api/v4/user"): (200, {"id": 42}),
            ("GET", notes + "?per_page=100&page=1"): (200, []),
            ("POST", notes): (201, {}),
        }
    )
    env = {
        "CI_API_V4_URL": url + "/api/v4",
        "CI_COMMIT_SHA": "0" * 40,
        "CI_MERGE_REQUEST_IID": "7",
        "CI_MERGE_REQUEST_PROJECT_ID": "81",
        "CI_MERGE_REQUEST_DIFF_BASE_SHA": base,
        "CI_MERGE_REQUEST_SOURCE_BRANCH_SHA": head,
        "NPU_PORT_GITLAB_TOKEN": "fixture",
    }
    report = tmp_path / "gl-code-quality-report.json"
    args = ["--report", str(report), "--fail-on-l1"]
    proc = run_bot("gitlab.mr_bot", repo, env, *args)
    assert proc.returncode == 1, proc.stderr
    rows = json.loads(report.read_text("utf-8"))
    assert len({r["fingerprint"] for r in rows}) == len(rows) == 5
    assert {r["severity"] for r in rows} == {"minor", "major", "critical"}
    assert {r["location"]["path"] for r in rows} == {"模型 file.py", "new.py"}
    assert all(r["description"] and r["location"]["lines"]["begin"] >= 1 for r in rows)
    assert all(headers["PRIVATE-TOKEN"] == "fixture" for *_, headers in calls)
    posted = calls[-1][2]["body"]
    assert posted.endswith(proc.stdout.strip())
    routes.update(
        {
            ("GET", notes + "?per_page=100&page=1"): (
                200,
                [{"author": {"id": 42}, "id": 123, "body": posted.splitlines()[0] + "\nstale"}],
            ),
            ("PUT", notes + "/123"): (200, {}),
        }
    )
    assert run_bot("gitlab.mr_bot", repo, env, *args).returncode == 1
    assert calls[-1][0] == "PUT"
    env.update(CI_COMMIT_SHA=head, CI_MERGE_REQUEST_SOURCE_BRANCH_SHA="", NPU_PORT_GITLAB_TOKEN="")
    calls.clear()
    assert run_bot("gitlab.mr_bot", repo, env, *args).returncode == 1
    assert json.loads(report.read_text("utf-8")) == rows and calls == []


@pytest.mark.parametrize("preamble", ["", "import torch\n"])
def test_separate_suggestions_register_backend_without_modifying_legacy_lines(history, preamble):
    repo, commit = history
    before = preamble + "legacy = x.cuda()\n\ndef f(tensor):\n    pass\n"
    base = commit({"m.py": before})
    source = before.replace("    pass", "    return tensor.cuda()  # keep")
    head = commit({"m.py": source})
    review = inspect(repo, base, head, "ascend", suggestions=True)
    (suggestion,) = review.suggestions
    assert suggestion.start == suggestion.end == len(source.splitlines())
    assert suggestion.lines == [
        "    import torch_npu as _npu_port_registration",
        "    return tensor.npu()  # keep",
    ]
    assert review.status(True) == 1


def test_changed_types_empty_deletions_and_report_fingerprint_after_line_shift(history):
    repo, commit = history
    base = commit({"x.txt": "x.cuda()\n", "delete.py": "y.cuda()\n", "same.py": "z.cuda()\n"})
    head = commit(
        {
            "x.txt": None,
            "x.py": "x.cuda()\n",
            "empty.py": "",
            "delete.py": "",
            "same.py": None,
            "renamed.py": "z.cuda()\n",
        }
    )
    first = inspect(repo, base, head, "ascend")
    assert first.errors == []
    assert [issue.hit.path for issue in first.issues] == ["x.py"]
    # An independently added file gets a stable fingerprint if unrelated lines are inserted above it.
    again = commit({"another.py": "torch_var.cuda()\n"})
    shifted = commit({"another.py": "# heading\n\ntorch_var.cuda()\n"})

    def get_issue(sha):
        return inspect(repo, head, sha, "ascend").issues[0]

    assert get_issue(again).fingerprint == get_issue(shifted).fingerprint
    assert get_issue(shifted).hit.line == 3


def test_multiline_dependency_and_unsupported_edits_remain_manual(history):
    repo, commit = history
    base = commit({"m.py": "from torch.cuda.amp import autocast\n\n\ndef f():\n    pass\n"})
    head = commit({"m.py": "from torch.cuda.amp import autocast\n\n\ndef f():\n    return autocast\n"})
    result = inspect(repo, base, head, "ascend", suggestions=True)
    assert result.status(True) == 1 and result.suggestions == []


def test_deletion_that_breaks_python_fails_the_scan(history):
    repo, commit = history
    base = commit({"m.py": "if True:\n    pass\n"})
    head = commit({"m.py": "if True:\n"})
    review = inspect(repo, base, head, "ascend")
    assert review.status(False) == 2 and "m.py" in review.errors[0]


def test_formatting_only_fix_and_rocm_policy(history):
    repo, commit = history
    base = commit({"m.py": "x.cuda()\n"})
    head = commit({"m.py": "x.cuda(  )\n"})
    assert inspect(repo, base, head, "ascend").status(True) == 0
    head = commit({"m.py": "x.cuda(  )\ny.cuda()\n"})
    assert inspect(repo, base, head, "rocm").issues == []
    assert inspect(repo, base, head, "ascend").status(True) == 1


def test_symbolic_link_with_python_name_is_not_read(history):
    repo, commit = history
    base = commit({})
    git = ["git", "-C", str(repo)]
    oid = (
        subprocess.check_output([*git, "hash-object", "-w", "--stdin"], input=b"outside.py").decode().strip()
    )
    subprocess.run([*git, "update-index", "--add", "--cacheinfo", f"120000,{oid},link.py"], check=True)
    subprocess.run([*git, "commit", "-qm", "link"], check=True)
    head = subprocess.check_output([*git, "rev-parse", "HEAD"]).decode().strip()
    review = inspect(repo, base, head, "ascend")
    assert review.files == 0 and review.status(True) == 0


def test_gitlab_api_failure_preserves_artifact(snapshots, tmp_path, forge):
    repo, base, head = snapshots
    url, routes, calls = forge
    mr = "/projects/18/merge_requests/4"
    routes["GET", mr] = (403, {"message": "Forbidden"})
    report = tmp_path / "quality.json"
    env = {
        "CI_API_V4_URL": url,
        "CI_COMMIT_SHA": head,
        "CI_MERGE_REQUEST_IID": "4",
        "CI_MERGE_REQUEST_PROJECT_ID": "18",
        "CI_MERGE_REQUEST_DIFF_BASE_SHA": base,
        "CI_MERGE_REQUEST_SOURCE_BRANCH_SHA": "",
        "NPU_PORT_GITLAB_TOKEN": "fixture",
    }
    proc = run_bot("gitlab.mr_bot", repo, env, "--report", str(report))
    assert proc.returncode == 2 and "HTTP 403" in proc.stderr
    assert calls[-1][0] == "GET" and len(json.loads(report.read_text("utf-8"))) == 5
