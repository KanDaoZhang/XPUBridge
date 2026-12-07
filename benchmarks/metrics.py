"""Coverage and migration metrics for a set of repository/backend measurements."""

from statistics import mean


def summary(group):
    valid = [b for b in group if "before" in b and not any(b["scan_errors"].values())]
    rates = [b["l1_clearance"] for b in valid if b["l1_clearance"] is not None]
    l2 = sum(b["before"]["L2"] for b in valid)
    fixed = sum(b["before"]["L2"] - b["after"]["L2"] for b in valid)
    return {
        "total": len(group),
        "scanned": len(valid),
        "rated": len(rates),
        "clearance": mean(rates) if rates else None,
        "l2": fixed / l2 if l2 else None,
        "loc": sum(b["lines"] for b in valid),
        "parsed": sum(b.get("ast_parsed", 0) for b in group),
        "python": sum(b.get("python_files", 0) for b in group),
        "idempotent": sum(b.get("second_diff") == [] and not b.get("replay_errors") for b in valid),
        "forward": sum(b.get("runtime", {}).get("status") == "pass" for b in group),
        "hits": [sum(b["before"][level] for b in valid) for level in ("L1", "L2", "L3")],
    }


def passes_static_thresholds(metrics):
    return (
        metrics["scanned"] == metrics["total"]
        and metrics["python"] > 0
        and metrics["parsed"] == metrics["python"]
        and (metrics["clearance"] is None or metrics["clearance"] > 0.95)
    )
