import io
import json
import sqlite3
import subprocess
import time
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from web.backend.app import create_app
from web.backend.sources import clone_project


@pytest.fixture
def console(tmp_path):
    src = tmp_path / "projects"
    src.mkdir()
    with TestClient(create_app(tmp_path / "jobs", src)) as client:
        yield client, src


def zip_bytes(entries):
    out = io.BytesIO()
    with ZipFile(out, "w") as z:
        for path, data in entries.items():
            z.writestr(path, data)
    return out.getvalue()


def finish(client, response):
    assert response.status_code == 202, response.text
    url = "/api/jobs/" + response.json()["id"]
    deadline = time.monotonic() + 15
    while client.get(url).json()["status"] not in ("completed", "failed"):
        assert time.monotonic() < deadline, "Scan failed to reach a terminal status"
        time.sleep(0.05)
    with client.websocket_connect(url + "/events") as ws:
        for _ in range(20):
            job = ws.receive_json()
            if job["status"] in ("completed", "failed"):
                break
    assert client.get(url).json() == job
    assert job["logs"][0] == "Scan queued"
    return url, job


def test_local_scan_exports_and_patch(console):
    client, root = console
    project = root / "example"
    project.mkdir()
    code = b"import torch\r\nx = torch.tensor(1).cuda()"
    (project / "model.py").write_bytes(code)
    (project / "assets").mkdir()
    (project / "assets" / "note.txt").write_text("kept")
    (project / "empty").mkdir()
    url, job = finish(
        client, client.post("/api/jobs", data={"kind": "local", "target": "910c", "source": "example"})
    )
    assert job["status"] == "completed", job
    result = client.get(url + "/result").json()
    assert result["automatic"] == result["summary"]["counts"]["L1"] == 1
    assert result["summary"]["lines_scanned"] == 2
    diff = client.get(url + "/diff", params={"path": "model.py"}).json()
    assert "+import torch_npu" in diff["patch"] and diff["oldRules"]["2"]
    assert diff["newRules"] and diff["findings"][0]["suggestion"]
    assert client.get(url + "/diff", params={"path": "../status.json"}).status_code == 404
    assert (project / "model.py").read_bytes() == code
    patch = client.get(url + "/export/patch")
    assert patch.status_code == 200 and "attachment" in patch.headers["content-disposition"]
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    subprocess.run(["git", "apply", "-"], input=patch.content, cwd=project, check=True)
    with ZipFile(io.BytesIO(client.get(url + "/export/zip").content)) as z:
        assert b".npu()" in z.read("model.py")
        assert (project / "model.py").read_bytes() == z.read("model.py")
        assert z.read("assets/note.txt") == b"kept" and "empty/" in z.namelist()
    assert "model.py" in client.get(url + "/export/html").text
    assert client.get(url + "/export/pdf").content.startswith(b"%PDF-")
    assert client.get("/api/jobs").json()[0]["id"] == job["id"]


def test_rocm_upload_custom_and_partial_scan(console):
    client, _ = console
    files = {"p.py": b"import torch\ny = torch.ops.my.op(x)\n", "bad.py": b"def broken(:\n"}
    rules = b"operators: {torch.ops.my.op: torch.ops.hip.op}"
    url, job = finish(
        client,
        client.post(
            "/api/jobs",
            data={"kind": "zip", "target": "mi300x"},
            files={"archive": ("model.zip", zip_bytes(files)), "custom_rules": ("custom.yaml", rules)},
        ),
    )
    assert job["status"] == "completed"
    result = client.get(url + "/result").json()
    assert result["errors"][0]["path"] == "bad.py" and result["automatic"] == 1
    with ZipFile(io.BytesIO(client.get(url + "/export/zip").content)) as z:
        assert b"torch.ops.hip.op" in z.read("p.py") and b"torch_npu" not in z.read("p.py")
        assert z.read("bad.py") == files["bad.py"]


def test_git_dispatch(console, monkeypatch):
    client, _ = console

    def clone(url, temp, dest):
        assert url == "https://example.com/org/model.git"
        (dest / "train.py").write_text("device = 'cuda'\n")

    monkeypatch.setattr("web.backend.app.clone_project", clone)
    _, job = finish(
        client,
        client.post(
            "/api/jobs", data={"kind": "git", "target": "910b", "source": "https://example.com/org/model.git"}
        ),
    )
    assert job["name"] == "model" and job["status"] == "completed"


def test_validation_and_failures(console):
    client, projects = console
    local = {"kind": "local", "target": "910b", "source": "."}
    for edits in (
        {"source": ".."},
        {"kind": "git", "source": "file:///private"},
        {"kind": "zip"},
        {"target": "cuda"},
    ):
        assert client.post("/api/jobs", data=local | edits).status_code == 422
    assert (
        client.post("/api/jobs", data=local, files={"custom_rules": ("r.yml", b"operators: [")}).status_code
        == 422
    )
    assert (
        client.post("/api/jobs", data=local, headers={"origin": "https://other.example"}).status_code == 403
    )
    for archive in (b"not a zip", zip_bytes({"../escape.py": b"x"})):
        url, job = finish(
            client,
            client.post(
                "/api/jobs",
                data={"kind": "zip", "target": "910b"},
                files={"archive": ("unsafe.zip", archive)},
            ),
        )
        assert job["status"] == "failed" and client.get(url + "/result").status_code == 409
    assert not (projects.parent / "escape.py").exists()
    assert client.get("/api/jobs/unknown").status_code == 404


def test_benchmarks_matches_recorded_measurements(console):
    client, _ = console
    response = client.get("/api/benchmarks")
    assert response.status_code == 200
    recorded = Path(__file__).resolve().parents[3] / "benchmarks/results.json"
    run = response.json()
    assert run == json.loads(recorded.read_text(encoding="utf-8"))
    assert len({r["name"] for r in run["targets"]}) == run["expected"] == 30
    assert len({r["category"] for r in run["targets"]}) == 5
    for backend in ("ascend", "rocm"):
        rows = [r["backends"][backend] for r in run["targets"]]
        assert sum(r["lines"] for r in rows) == 69895
        assert sum(r["python_files"] for r in rows) == sum(r["ast_parsed"] for r in rows) == 205
        assert all(r["after"]["L1"] == 0 and r["runtime"]["status"] == "pass" for r in rows)


def test_offline_demos(console, monkeypatch):
    client, _ = console
    monkeypatch.setattr("web.backend.app.analyze", lambda *args: pytest.fail("Demo triggered a scan"))
    assert client.get("/api/health").json()["status"] == "ok"
    catalog = client.get("/api/demos").json()
    assert {d["name"] for d in catalog} == {"nanoGPT", "BLIP", "DiT"}
    for demo in catalog:
        url = "/api/jobs/" + demo["id"]
        assert client.get(url).json()["status"] == "completed"
        result = client.get(url + "/result").json()
        assert result["engine_version"] == client.get("/api/health").json()["version"]
        assert result["summary"]["files_scanned"] > 0 and result["risks"]
        assert client.get(url + "/diff", params={"path": result["files"][0]["path"]}).status_code == 200
        for fmt in ("html", "pdf", "patch", "zip"):
            assert client.get(url + "/export/" + fmt).status_code == 200


def test_status_survives_restart(tmp_path):
    jobs = tmp_path / "jobs"
    root = tmp_path / "project"
    root.mkdir()
    with TestClient(create_app(jobs, root)) as client:
        url, finished = finish(
            client, client.post("/api/jobs", data={"kind": "local", "target": "910b", "source": "."})
        )
    with sqlite3.connect(jobs / "jobs.sqlite3") as db:
        db.execute(
            "UPDATE jobs SET payload = ? WHERE id = ?",
            (json.dumps({**finished, "status": "running"}), finished["id"]),
        )
    db.close()
    with TestClient(create_app(jobs, root)) as client:
        assert client.get(url).json()["status"] == "failed"


def test_websocket_running_and_terminal_events(console, monkeypatch):
    client, _ = console
    release = Event()

    def wait_for_client(root, output, name, rules, log):
        log(25, "Scanning files")
        assert release.wait(timeout=5)

    monkeypatch.setattr("web.backend.app.analyze", wait_for_client)
    response = client.post("/api/jobs", data={"kind": "local", "target": "910b", "source": "."})
    url = "/api/jobs/" + response.json()["id"]
    with client.websocket_connect(url + "/events") as ws:
        state = ws.receive_json()
        while state["progress"] < 25:
            state = ws.receive_json()
        assert state["status"] == "running" and client.get(url + "/result").status_code == 409
        release.set()
        assert ws.receive_json()["status"] == "completed"


def test_adjacent_rule_attribution(console):
    client, root = console
    (root / "main.py").write_text("import torch\ntorch.cuda.empty_cache()\ntorch.cuda.synchronize()\n")
    url, _ = finish(client, client.post("/api/jobs", data={"kind": "local", "target": "910b", "source": "."}))
    diff = client.get(url + "/diff", params={"path": "main.py"}).json()
    assert diff["newRules"]["1"] == ["backend.registration"]
    assert diff["newRules"]["3"] == diff["oldRules"]["2"]
    assert diff["newRules"]["4"] == diff["oldRules"]["3"]
    assert diff["oldRules"]["2"] != diff["oldRules"]["3"]


def test_public_git_rejects_private_dns(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "web.backend.sources.socket.getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("127.0.0.1", 443))]
    )
    with pytest.raises(ValueError, match="public addresses"):
        clone_project("https://example.org/org/repo.git", tmp_path, tmp_path)
