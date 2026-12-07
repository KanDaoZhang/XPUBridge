import asyncio
import json
import os
import re
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZipFile

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from npu_port.backends import registry

from .analysis import analyze, diff_key
from .sources import MAX_ARCHIVE, clone_project, copy_project, local_project, public_url, unpack

ROOT = Path(__file__).resolve().parents[2]
DEMOS = ROOT / "web/demos"
CATALOG = {d["id"]: d for d in json.loads((DEMOS / "catalog.json").read_text())}
FORMATS = {
    "patch": ("migration.patch", "text/x-diff"),
    "zip": ("repository.zip", "application/zip"),
    "html": ("report.html", "text/html"),
    "pdf": ("report.pdf", "application/pdf"),
}
Target = Literal["910b", "910c", "mi300x"]


class Job(BaseModel):
    id: str
    name: str
    source: str
    target: Target
    status: Literal["queued", "running", "completed", "failed"]
    progress: int = Field(ge=0, le=100)
    logs: list[str]
    created: str | None = None


async def save_upload(upload, path, limit):
    size = 0
    with path.open("wb") as stream:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, "Upload exceeds the size limit.")
            stream.write(chunk)


def create_app(data: Path | None = None, source_root: Path | None = None):
    jobs = (data or Path(os.getenv("PORT_DATA_DIR", ROOT / ".npu-port-web/jobs"))).resolve()
    allowed = (source_root or Path(os.getenv("PORT_SOURCE_ROOT", ROOT))).resolve()
    slots = BoundedSemaphore(8)
    database = jobs / "jobs.sqlite3"

    def persist(job):
        with closing(sqlite3.connect(database)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO jobs (id, payload) VALUES (?, ?)", (job.id, job.model_dump_json())
            )

    def all_jobs():
        with closing(sqlite3.connect(database)) as db:
            return [Job.model_validate_json(row[0]) for row in db.execute("SELECT payload FROM jobs")]

    @asynccontextmanager
    async def lifespan(app):
        jobs.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        for job in all_jobs():
            if job.status in ("running", "queued"):
                job.status = "failed"
                job.logs.append("The service restarted before this scan finished. Submit a new scan.")
                persist(job)
        with ThreadPoolExecutor(max_workers=2) as pool:
            app.state.pool = pool
            yield

    api = FastAPI(title="NPU Port Console", lifespan=lifespan)

    @api.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-origin submissions are disabled."}, status_code=403)
        return await call_next(request)

    def state(job_id):
        if job_id in CATALOG:
            d = CATALOG[job_id]
            return Job(**d, status="completed", progress=100, logs=["Loaded offline SDK snapshot"])
        if re.fullmatch(r"[a-f0-9]{32}", job_id):
            with closing(sqlite3.connect(database)) as db:
                row = db.execute("SELECT payload FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row:
                return Job.model_validate_json(row[0])
        raise HTTPException(404, "Job not found.")

    def content(job_id, filename):
        job = state(job_id)
        if job.status != "completed":
            raise HTTPException(409, "Results are available after the scan completes.")
        if job_id in CATALOG:
            archive = DEMOS / (job_id.removeprefix("demo-") + ".zip")
            with ZipFile(archive) as bundle:
                try:
                    return bundle.read(filename)
                except KeyError:
                    raise HTTPException(404, "File not found.") from None
        path = jobs / job_id / filename
        if not path.is_file():
            raise HTTPException(404, "File not found.")
        return path

    def as_json(job_id, filename):
        item = content(job_id, filename)
        return (
            FileResponse(item, media_type="application/json")
            if isinstance(item, Path)
            else Response(item, media_type="application/json")
        )

    def run(job, kind, source, temp, rules):
        folder = jobs / job.id

        def log(progress, msg):
            job.progress = progress
            job.logs.append(msg)
            persist(job)

        try:
            job.status = "running"
            log(10, "Preparing isolated source snapshot")
            root = Path(temp.name) / "project"
            root.mkdir()
            if kind == "local":
                copy_project(source, root, jobs)
            elif kind == "git":
                clone_project(source, Path(temp.name), root)
            else:
                unpack(Path(temp.name) / "upload.zip", root)
            analyze(root, folder, job.name, rules, log)
            job.status = "completed"
            log(100, "Assessment and downloads are ready")
        except Exception as exc:
            job.status = "failed"
            msg = (
                "Git clone failed. Check the public repository URL and network connection."
                if isinstance(exc, subprocess.CalledProcessError)
                else str(exc)
            )
            log(job.progress, msg.replace(str(temp.name), "snapshot"))
        finally:
            try:
                temp.cleanup()
            finally:
                slots.release()

    @api.get("/api/health")
    def health():
        return {"status": "ok", "version": version("npu-port")}

    @api.get("/api/demos")
    def demos():
        return list(CATALOG.values())

    @api.get("/api/benchmarks")
    def benchmarks():
        results = ROOT / "benchmarks/results.json"
        if not results.is_file():
            raise HTTPException(503, "Benchmark results are unavailable.")
        return FileResponse(results, media_type="application/json")

    @api.get("/api/jobs", response_model=list[Job])
    def history():
        return sorted(all_jobs(), key=lambda job: job.created or "", reverse=True)

    @api.post("/api/jobs", status_code=202, response_model=Job)
    async def submit(
        kind: Annotated[Literal["local", "git", "zip"], Form()],
        target: Annotated[Target, Form()],
        source: Annotated[str, Form()] = "",
        archive: Annotated[UploadFile | None, File()] = None,
        custom_rules: Annotated[UploadFile | None, File()] = None,
    ):
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Scan queue is full. Try again after a scan finishes.")
        temp = None
        try:
            temp = TemporaryDirectory(dir=jobs, prefix=".npu-port-input-")
            work = Path(temp.name)
            if kind == "local":
                source = local_project(source, allowed)
                if source.is_relative_to(jobs):
                    raise ValueError("Choose a project outside the job storage directory.")
                name = source.name
            elif kind == "git":
                name = public_url(source).path.rstrip("/").split("/")[-1].removesuffix(".git")
            else:
                if not archive or not (archive.filename or "").lower().endswith(".zip"):
                    raise ValueError("Select a .zip source archive.")
                await save_upload(archive, work / "upload.zip", MAX_ARCHIVE)
                name = Path(archive.filename).stem
            custom = None
            if custom_rules:
                custom = work / "rules.yaml"
                await save_upload(custom_rules, custom, 128 * 1024)
            rules = registry.get("rocm" if target == "mi300x" else "ascend").rulebook(custom)
            job = Job(
                id=uuid4().hex,
                name=name,
                source=str(source) if kind != "zip" else archive.filename,
                target=target,
                status="queued",
                progress=0,
                logs=["Scan queued"],
                created=datetime.now(timezone.utc).isoformat(),
            )
            (jobs / job.id).mkdir()
            persist(job)
            api.state.pool.submit(run, job.model_copy(deep=True), kind, source, temp, rules)
            return job
        except Exception as exc:
            if temp:
                temp.cleanup()
            slots.release()
            if isinstance(exc, ValueError):
                raise HTTPException(422, str(exc)) from None
            raise

    @api.get("/api/jobs/{job_id}", response_model=Job)
    def status(job_id: str):
        return state(job_id)

    @api.get("/api/jobs/{job_id}/result")
    def result(job_id: str):
        return as_json(job_id, "result.json")

    @api.get("/api/jobs/{job_id}/diff")
    def diff(job_id: str, path: str):
        return as_json(job_id, diff_key(path))

    @api.get("/api/jobs/{job_id}/export/{fmt}")
    def export(job_id: str, fmt: str):
        if fmt not in FORMATS:
            raise HTTPException(404, "Unknown export format.")
        filename, mime = FORMATS[fmt]
        item = content(job_id, filename)
        download = f"{job_id}-{filename}"
        if isinstance(item, Path):
            return FileResponse(item, filename=download, media_type=mime)
        return Response(
            item, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{download}"'}
        )

    @api.websocket("/api/jobs/{job_id}/events")
    async def events(ws: WebSocket, job_id: str):
        if ws.headers.get("origin") and urlsplit(ws.headers["origin"]).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
        await ws.accept()
        last = -1
        try:
            while True:
                job = state(job_id)
                if len(job.logs) != last:
                    await ws.send_json(job.model_dump())
                    last = len(job.logs)
                if job.status in ("failed", "completed"):
                    await ws.close()
                    return
                await asyncio.sleep(0.15)
        except HTTPException:
            await ws.close(code=1008)
        except WebSocketDisconnect:
            pass

    dist = ROOT / "web/frontend/dist"
    if dist.is_dir():
        api.mount("/", StaticFiles(directory=dist, html=True), name="console")
    return api


app = create_app()
