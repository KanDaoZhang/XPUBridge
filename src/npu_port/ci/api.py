"""Small JSON client for the two forge APIs, including self-hosted endpoints."""

import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class Api:
    def __init__(self, base, header, token):
        self.base = base.rstrip("/")
        self.header = header
        self.token = token

    def request(self, method, path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        req = Request(
            self.base + path,
            data=body,
            method=method,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "npu-port-ci",
            },
        )
        req.add_unredirected_header(self.header, self.token)
        try:
            with urlopen(req, timeout=30) as response:
                return json.load(response)
        except HTTPError as exc:
            raise ValueError(f"{method} {path}: HTTP {exc.code} {exc.reason}") from exc

    def pages(self, path):
        page = 1
        while True:
            rows = self.request("GET", f"{path}?per_page=100&page={page}")
            yield from rows
            if len(rows) < 100:
                return
            page += 1


def upsert(api, collection, resource, marker, markdown, ours, method):
    body = marker + "\n" + markdown
    for row in api.pages(collection):
        if ours(row) and row["body"].startswith(marker + "\n"):
            if row["body"] != body:
                api.request(method, f"{resource}/{int(row['id'])}", {"body": body})
            return
    api.request("POST", collection, {"body": body})
