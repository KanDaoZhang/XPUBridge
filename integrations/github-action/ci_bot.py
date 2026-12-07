"""Run against a local Git object database and a GitHub pull_request event."""

import argparse
import json
import os
import sys
from pathlib import Path

from npu_port.backends import registry
from npu_port.ci.api import Api, upsert
from npu_port.ci.diff import git, revision
from npu_port.ci.review import inspect


def publish(api, repo, number, base, review, login):
    pull = f"/repos/{repo}/pulls/{number}"
    live = api.request("GET", pull)
    if live["head"]["sha"] != review.head or live["base"]["sha"] != base:
        raise ValueError("PR revisions changed during analysis. Run the review for the current head.")
    marker = f"<!-- npu-port:{review.target} -->"

    def ours(row):
        return row["user"]["login"] == login

    issues = f"/repos/{repo}/issues"
    upsert(api, f"{issues}/{number}/comments", issues + "/comments", marker, review.markdown(), ours, "PATCH")
    comments = [s.comment() for s in review.suggestions]
    comments = [c for c in comments if len(c["body"].encode()) < 60000][:50]
    if not comments:
        return
    review_marker = f"<!-- npu-port:{review.target}:{review.head} -->"
    if any(ours(r) and r["body"] == review_marker for r in api.pages(pull + "/reviews")):
        return
    api.request(
        "POST",
        pull + "/reviews",
        {"commit_id": review.head, "event": "COMMENT", "body": review_marker, "comments": comments},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--target", choices=registry.names(), default="ascend")
    parser.add_argument("--fail-on-l1", action="store_true")
    parser.add_argument("--no-comment", action="store_true", help="Write the job summary only")
    args = parser.parse_args(argv)
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        pr = event["pull_request"]
        head, base = revision(pr["head"]["sha"]), revision(pr["base"]["sha"])
        ancestor = git(args.repo, "merge-base", base, head).decode().strip()
        fork_readonly = (
            os.getenv("GITHUB_EVENT_NAME") == "pull_request"
            and pr["head"]["repo"]["full_name"] != pr["base"]["repo"]["full_name"]
        )
        read_only = (
            args.no_comment
            or fork_readonly
            or (
                os.getenv("GITHUB_EVENT_NAME") == "pull_request"
                and event.get("sender", {}).get("login") == "dependabot[bot]"
            )
        )
        result = inspect(args.repo, ancestor, head, args.target, suggestions=not read_only)
        markdown = result.markdown()
        print(markdown)
        if path := os.getenv("GITHUB_STEP_SUMMARY"):
            with open(path, "a", encoding="utf-8") as summary:
                print(markdown, file=summary)
        if not read_only:
            api = Api(os.environ["GITHUB_API_URL"], "Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
            publish(
                api,
                os.environ["GITHUB_REPOSITORY"],
                int(event["number"]),
                base,
                result,
                os.getenv("NPU_PORT_BOT_LOGIN", "github-actions[bot]"),
            )
        return result.status(args.fail_on_l1)
    except (KeyError, ValueError, OSError) as exc:
        print(f"npu-port PR review failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
