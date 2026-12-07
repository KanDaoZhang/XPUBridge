"""Render the Markdown and standalone HTML reports solely from a completed results JSON."""

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path

from metrics import summary

HERE = Path(__file__).resolve().parent
BACKENDS = {"ascend": "Ascend", "rocm": "ROCm"}
EMPTY = "—"


def pct(value):
    return EMPTY if value is None else f"{value:.2%}"


def pair(a, b):
    return f"{a} → {b}"


def table_md(headers, rows):
    def line(row):
        return "| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def table_html(headers, rows):
    def cells(tag, row):
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in row) + "</tr>"

    return (
        '<div class="scroll"><table><thead>'
        + cells("th", headers)
        + "</thead><tbody>"
        + "".join(cells("td", row) for row in rows)
        + "</tbody></table></div>"
    )


def render(data):
    targets = data["targets"]
    if not targets or len(targets) != data["expected"] or len({t["name"] for t in targets}) != len(targets):
        raise ValueError("incomplete or duplicate results")
    groups = defaultdict(list)
    totals = {k: [] for k in BACKENDS}
    details, probes, failures = [], [], []
    for t in targets:
        scope = ", ".join(t["paths"])
        for k, label in BACKENDS.items():
            b = t["backends"].get(k, {})
            groups[t["category"], label].append(b)
            totals[k].append(b)
            row = [t["name"], t["commit"][:10], label]
            if "before" not in b:
                details.append([*row, *([EMPTY] * 10), "异常"])
                failures.append(
                    [
                        t["name"],
                        label,
                        "采集",
                        (b.get("error") or t.get("error") or "缺行").strip().splitlines()[-1],
                    ]
                )
                continue
            runtime = b["runtime"]
            status = {"pass": "通过", "fail": "失败", "blocked": "阻塞", "not_run": "未运行"}[
                runtime["status"]
            ]
            details.append(
                [
                    *row,
                    b["lines"],
                    *(pair(b["before"][lv], b["after"][lv]) for lv in ("L1", "L2", "L3")),
                    pct(b["l1_clearance"]),
                    pct(b["l2_fix_rate"]),
                    pair(b["risks_before"], b["risks_after"]),
                    f"{b['ast_parsed']}/{b['python_files']}",
                    len(b["second_diff"]) if not b["replay_errors"] else "重跑异常",
                    f"{b['static_seconds']:.1f}",
                    status,
                ]
            )
            if runtime["status"] != "pass":
                failures.append(
                    [t["name"], label, runtime.get("stage", "Mock"), runtime.get("error", status)]
                )
            for stage, errors in (
                ("AST", b["ast_errors"]),
                ("原始扫描", b["scan_errors"]["before"]),
                ("迁移后扫描", b["scan_errors"]["after"]),
                ("迁移", b["migration_errors"]),
                ("二次迁移", b["replay_errors"]),
            ):
                for error in errors:
                    msg = error.get("reason") or error.get("message") or error.get("error") or error["trace"]
                    failures.append(
                        [t["name"], label, stage, error["path"] + " · " + msg.strip().splitlines()[-1]]
                    )
        runtime = next(
            (b["runtime"] for b in t["backends"].values() if b.get("runtime", {}).get("entry")), {}
        )
        entry = " · ".join([runtime["file"], runtime["entry"]]) if runtime else EMPTY
        probes.append([t["name"], scope, entry, f"{t['seconds']:.1f}" if "seconds" in t else EMPTY])

    headers = (
        "仓库",
        "提交",
        "后端",
        "源码行",
        "L1",
        "L2",
        "L3",
        "L1 清零率",
        "L2 修复率",
        "性能风险",
        "AST",
        "二次差异文件",
        "静态秒",
        "Mock",
    )
    track_headers = (
        "赛道",
        "后端",
        "完整扫描",
        "源码行",
        "L1 宏平均",
        "有 L1 的仓库",
        "L2 修复率",
        "AST 文件",
        "幂等仓库",
        "Mock 通过",
    )
    track_rows, charts = [], []
    for (category, label), group in groups.items():
        s = summary(group)
        track_rows.append(
            [
                category,
                label,
                f"{s['scanned']}/{s['total']}",
                s["loc"],
                pct(s["clearance"]),
                s["rated"],
                pct(s["l2"]),
                f"{s['parsed']}/{s['python']}",
                f"{s['idempotent']}/{s['total']}",
                f"{s['forward']}/{s['total']}",
            ]
        )
        if label == "Ascend":
            charts.append((category, s["hits"]))

    count = len(targets)
    env = data["environment"]
    intro = (
        f"{count} 个固定提交，{len(groups) // len(BACKENDS)} 个赛道。使用 {data['workers']} 个工作进程，"
        f"总耗时 {data['wall_seconds']:.1f} 秒。运行始于 {data['started_utc']}。"
    )
    config = f"{env['platform']} · Python {env['python']} · PyTorch {env['torch']} · LibCST {env['libcst']}"
    key_rows = []
    for k, group in totals.items():
        s = summary(group)
        key_rows.append(
            [
                BACKENDS[k],
                f"{s['scanned']}/{count}",
                pct(s["clearance"]),
                s["rated"],
                pct(s["l2"]),
                f"{s['parsed']}/{s['python']}",
                f"{s['idempotent']}/{count}",
                f"{s['forward']}/{count}",
            ]
        )
    key_headers = (
        "后端",
        "完整扫描",
        "L1 宏平均",
        "有 L1 的仓库",
        "L2 修复率",
        "AST 文件",
        "幂等仓库",
        "Mock 通过",
    )
    note = (
        "箭头表示迁移前后。L1 和 L2 比率均为诊断数的净减少量除以原始数量。L1 宏平均只纳入有原始 L1 的完整扫描，"
        "L2 汇总按原始命中数加权，空分母记为 —。性能风险为静态审计命中数。AST 分母包括选区内的全部 Python 文件。"
        "每个后端均从同一 Git 原件独立迁移，按文件字节比较二次执行结果。Mock 在 CPU 上导入表中指定的迁移文件，"
        "以小规模输入运行对应组件，检查输出形状和有限值。覆盖范围限于列出的组件，端到端运行和真卡性能需单独验证。"
    )
    sections = [
        ("总体结果", key_headers, key_rows),
        ("分赛道统计", track_headers, track_rows),
        ("逐仓库结果", headers, details),
        ("源码范围与验证入口", ("仓库", "扫描路径", "单步入口", "仓库总秒"), probes),
    ]
    if failures:
        sections.append(("异常明细", ("仓库", "后端", "阶段", "原因"), failures))
    md = ["# PyTorch 跨仓库迁移评测", intro, config, note]
    for name, heads, rows in sections:
        md.extend([f"## {name}", table_md(heads, rows)])

    maximum = max(1, *(sum(values) for _, values in charts))
    bars = []
    for name, values in charts:
        segments = "".join(
            f'<i class="l{i}" style="width:{n / maximum:.5%}" title="L{i} · {n}"></i>'
            for i, n in enumerate(values, 1)
        )
        bars.append(
            f'<div class="barrow"><span>{html.escape(name)}</span><div class="bar">{segments}</div>'
            f"<span>{values[0]} / {values[1]} / {values[2]}</span></div>"
        )
    chart = (
        '<section><h2>Ascend 迁移前诊断分布</h2><p class="legend">'
        '<b class="l1"></b>L1　<b class="l2"></b>L2　<b class="l3"></b>L3</p>' + "".join(bars) + "</section>"
    )
    body = []
    for name, heads, rows in sections:
        if name == "分赛道统计":
            body.append(chart)
        body.append(f"<section><h2>{name}</h2>{table_html(heads, rows)}</section>")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PyTorch 跨仓库迁移评测</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#162c37;background:#f4f6f5;font:15px/1.65 Inter,"Microsoft YaHei",sans-serif}
header{background:#183c41;color:#fff;padding:34px max(5vw,24px)}h1{font-size:clamp(26px,4vw,46px);margin:0}
header p{margin:6px 0}main{max-width:1600px;margin:auto;padding:16px 4vw 50px}section{margin:28px 0}
h2{font-size:22px;margin:0 0 12px}.scroll{overflow-x:auto;border:1px solid #d2dedc;background:white}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:8px 12px;text-align:left;vertical-align:top}
th{background:#e3ecea;white-space:nowrap}td{border-top:1px solid #e8edec}tr:nth-child(even){background:#f8faf9}
.barrow{display:grid;grid-template-columns:minmax(7em,14em) minmax(40px,1fr) 9em;gap:12px;align-items:center;margin:8px 0}
.bar{height:16px;background:#e2e8e7;display:flex}.l1{background:#086f69}.l2{background:#b88934}.l3{background:#665283}
.legend b{display:inline-block;width:12px;height:12px;margin-right:6px}summary{cursor:pointer;color:#155f5b}
</style>"""
    page += (
        f"<header><h1>PyTorch 跨仓库迁移评测</h1><p>{html.escape(intro)}</p><p>{html.escape(config)}</p></header>"
        f"<main><details open><summary>度量与验证范围</summary><p>{html.escape(note)}</p></details>"
        + "".join(body)
        + "</main></html>\n"
    )
    return "\n\n".join(md) + "\n", page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    md, page = render(json.loads(args.results.read_text("utf-8")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "BENCHMARK_REPORT.md").write_text(md, "utf-8")
    (args.output_dir / "report.html").write_text(page, "utf-8")


if __name__ == "__main__":
    main()
