"""Review the source side of a GitLab MR and export a Code Quality artifact."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from npu_port.backends import registry
from npu_port.ci.api import Api, upsert
from npu_port.ci.review import inspect


def write_report(path, issues):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as out:
        json.dump([issue.code_quality() for issue in issues], out, ensure_ascii=False, indent=2)
        out.write("\n")
    Path(out.name).replace(path)


def publish(api, project, iid, result):
    mr = f"/projects/{int(project)}/merge_requests/{int(iid)}"
    if api.request("GET", mr)["sha"] != result.head:
        raise ValueError("MR head changed during analysis. Run the review for the current head.")
    author = api.request("GET", "/user")["id"]
    notes = mr + "/notes"
    upsert(
        api,
        notes,
        notes,
        f"<!-- npu-port:{result.target} -->",
        result.markdown(),
        lambda row: row["author"]["id"] == author,
        "PUT",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--report", type=Path, default=Path("gl-code-quality-report.json"))
    parser.add_argument("--target", choices=registry.names(), default="ascend")
    parser.add_argument("--fail-on-l1", action="store_true")
    args = parser.parse_args(argv)
    try:
        head = os.getenv("CI_MERGE_REQUEST_SOURCE_BRANCH_SHA") or os.environ["CI_COMMIT_SHA"]
        result = inspect(args.repo, os.environ["CI_MERGE_REQUEST_DIFF_BASE_SHA"], head, args.target)
        write_report(args.report, result.issues)
        print(result.markdown())
        if token := os.getenv("NPU_PORT_GITLAB_TOKEN"):
            api = Api(os.environ["CI_API_V4_URL"], "PRIVATE-TOKEN", token)
            publish(
                api, os.environ["CI_MERGE_REQUEST_PROJECT_ID"], os.environ["CI_MERGE_REQUEST_IID"], result
            )
        return result.status(args.fail_on_l1)
    except (KeyError, ValueError, OSError) as exc:
        print(f"npu-port MR review failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
