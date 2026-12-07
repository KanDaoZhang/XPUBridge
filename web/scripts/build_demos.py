"""Regenerate checked-in SDK snapshots: python -m web.scripts.build_demos."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZIP_DEFLATED, ZipFile

from npu_port.backends import registry
from web.backend.analysis import analyze
from web.backend.sources import unpack

ROOT = Path(__file__).resolve().parents[2]
DEMOS = ROOT / "web/demos"


def main():
    cache = ROOT / ".npu-port-web"
    cache.mkdir(exist_ok=True)
    for demo in json.loads((DEMOS / "catalog.json").read_text()):
        filename = demo["id"].removeprefix("demo-") + ".zip"
        archive = cache / filename
        if not archive.exists():
            urlretrieve(f"https://codeload.github.com/{demo['source']}/zip/{demo['revision']}", archive)
        with ZipFile(archive) as source:
            if source.comment.decode("ascii") != demo["revision"]:
                raise ValueError(f"{archive} does not match the pinned revision {demo['revision']}")
        with TemporaryDirectory(dir=cache) as tmp:
            temp = Path(tmp)
            extract = temp / "extract"
            extract.mkdir()
            unpack(archive, extract)
            (root,) = extract.iterdir()
            if demo["name"] != "nanoGPT":
                subset = temp / "subset"
                subset.mkdir()
                for path in root.iterdir():
                    if path.name.startswith("LICENSE") or (demo["name"] == "DiT" and path.suffix == ".py"):
                        shutil.copy2(path, subset / path.name)
                if demo["name"] == "BLIP":
                    shutil.copytree(root / "models", subset / "models")
                root = subset
            output = temp / "output"
            output.mkdir()
            backend = "rocm" if demo["target"] == "mi300x" else "ascend"
            analyze(
                root,
                output,
                demo["name"],
                registry.get(backend).rulebook(),
                lambda value, msg: print(demo["name"], value, msg, flush=True),
            )
            snapshot = temp / filename
            with ZipFile(snapshot, "w", ZIP_DEFLATED) as bundle:
                for path in sorted(output.rglob("*")):
                    if path.is_file():
                        bundle.write(path, path.relative_to(output).as_posix())
            snapshot.replace(DEMOS / filename)


if __name__ == "__main__":
    main()
