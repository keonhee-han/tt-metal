# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Combine several profile_demo.py outputs and report the spread. Pure Python, no device needed.

    python models/experimental/llava/tools/summarize_runs.py profiles/profile_*.json
    python models/experimental/llava/tools/summarize_runs.py profiles/profile_*.json --depth clip_depth.json \\
        --write-results models/experimental/llava/tools/RESULTS.md

Runs are grouped by board (N150: one chip, N300: two) and ordered by timestamp within a board. The
first run on a board normally includes kernel compilation and weight caching, so figures are reported
both for all runs and without the first. When both boards are present a comparison is added. Runs
that failed are listed with the stage they reached and are left out of the figures.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("llava_timing", Path(__file__).parent / "timing.py")
_timing = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_timing)

METRICS = (
    ("time_to_first_token_s", "Time to first token", "s"),
    ("vision_s", "Vision (CLIP, projector, PCC reference)", "s"),
    ("llm_load_s", "Model build and weight load (includes device reopen)", "s"),
    ("prefill_s", "Prefill", "s"),
    ("decode_step_median_s", "Decode step, median without the first step", "s"),
    ("decode_tokens_per_s", "Decode throughput", "tokens/s"),
)
BEGIN, END = "<!-- BEGIN MEASURED -->", "<!-- END MEASURED -->"


def load_runs(paths):
    runs = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        summary = dict(data["summary"])
        steady = summary.get("decode_step_excluding_first") or summary.get("decode_step")
        summary["decode_step_median_s"] = steady["median_s"] if steady else None
        metadata = data.get("metadata", {})
        board = (metadata.get("mesh_device") or summary.get("mesh_device") or "unknown").upper()
        runs.append({"path": str(path), "metadata": metadata, "summary": summary, "board": board})
    runs.sort(key=lambda r: r["metadata"].get("timestamp_utc") or "")
    return runs


def consistency_warnings(runs):
    warnings = []
    for key, what in (("git_commit", "commits"), ("image_sha256", "images")):
        values = {r["metadata"].get(key) for r in runs}
        if len(values) > 1:
            warnings.append(f"runs mix different {what}: {sorted(str(v) for v in values)}")
    if any(r["metadata"].get("git_dirty") for r in runs):
        warnings.append("at least one run was made with uncommitted changes")
    return warnings


def by_board(runs):
    groups = {}
    for run in runs:
        groups.setdefault(run["board"], []).append(run)
    return dict(sorted(groups.items()))


def failed(run):
    return bool(run["summary"].get("error"))


def table(runs):
    """Per-metric statistics over the runs that completed."""
    good = [r for r in runs if not failed(r)]
    rows = []
    for key, title, unit in METRICS:
        every = [r["summary"].get(key) for r in good if r["summary"].get(key) is not None]
        warm = [r["summary"].get(key) for r in good[1:] if r["summary"].get(key) is not None]
        rows.append(
            {"key": key, "title": title, "unit": unit, "all": _timing._stats(every), "warm": _timing._stats(warm)}
        )
    return rows


def _cell(stats, unit):
    if not stats:
        return "n/a"
    return f"{stats['median_s']:.2f} {unit} (min {stats['min_s']:.2f}, max {stats['max_s']:.2f}, n={stats['count']})"


def comparison(tables, base="N150", other="N300"):
    """Median on each board and their ratio, using runs without the warm-up where there are any."""
    if base not in tables or other not in tables:
        return []
    rows = []
    for row_a, row_b in zip(tables[base], tables[other]):
        a = (row_a["warm"] or row_a["all"] or {}).get("median_s")
        b = (row_b["warm"] or row_b["all"] or {}).get("median_s")
        if a is None or b is None or a == 0 or b == 0:
            continue
        # For a rate, higher is better; for a time, lower is better. Report the speed-up either way.
        speedup = b / a if row_a["unit"].endswith("/s") else a / b
        rows.append({"title": row_a["title"], "unit": row_a["unit"], "base": a, "other": b, "speedup": speedup})
    return rows


def markdown(runs, depth=None):
    groups = by_board(runs)
    tables = {board: table(group) for board, group in groups.items()}
    lines = []
    for board, group in groups.items():
        meta = group[-1]["metadata"]
        done = [r for r in group if not failed(r)]
        lines += [
            f"**{board}**: {len(done)} completed run(s) of {len(group)}. Commit: {meta.get('git_commit')}. "
            f"Image: {meta.get('image_name')}. Last run: {meta.get('timestamp_utc')}.",
            "",
            "| Metric | All runs (median) | Without the first run (median) |",
            "|---|---|---|",
        ]
        for row in tables[board]:
            lines.append(f"| {row['title']} | {_cell(row['all'], row['unit'])} | {_cell(row['warm'], row['unit'])} |")
        for run in group:
            if failed(run):
                err = run["summary"]["error"]
                lines.append(
                    f"\nFailed run ({Path(run['path']).name}): stopped in stage `{err.get('last_stage')}` with "
                    f"{err.get('type')}: {str(err.get('message'))[:200]}"
                )
        lines.append("")
    compared = comparison(tables)
    if compared:
        lines += [
            "**N300 against N150** (medians without the first run where available)",
            "",
            "| Metric | N150 | N300 | N300 speed-up |",
            "|---|---|---|---|",
        ]
        for row in compared:
            unit = row["unit"]
            cells = f"{row['base']:.2f} {unit} | {row['other']:.2f} {unit} | {row['speedup']:.2f}x"
            lines.append(f"| {row['title']} | {cells} |")
        lines.append("")
    for warning in consistency_warnings(runs):
        lines.append(f"Warning: {warning}.")
    if depth:
        lines += ["", f"CLIP against depth. Board: {depth.get('mesh')}. Model: {depth.get('model')}.", ""]
        names = [c["input"] for c in depth["curves"]]
        lines.append("| Blocks | " + " | ".join(f"PCC, {n} | Rel. error, {n}" for n in names) + " |")
        lines.append("|---|" + "---|---|" * len(names))
        for i, blocks in enumerate(depth["depths"]):
            cells = " | ".join(f"{c['rows'][i]['pcc']:.4f} | {c['rows'][i]['rel_err']:.4f}" for c in depth["curves"])
            lines.append(f"| {blocks} | {cells} |")
    return "\n".join(lines).rstrip()


def write_results(path, block):
    path = Path(path)
    text = path.read_text() if path.exists() else f"{BEGIN}\n{END}\n"
    if BEGIN not in text or END not in text:
        raise SystemExit(f"{path} has no {BEGIN} / {END} markers")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{BEGIN}\n{block}\n{END}{tail}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="JSON files written by profile_demo.py --out")
    parser.add_argument("--depth", default=None, help="JSON file written by eval_clip_depth.py --out")
    parser.add_argument("--write-results", default=None, help="Markdown file whose measured block to replace")
    args = parser.parse_args(argv)

    runs = load_runs(args.runs)
    depth = json.load(open(args.depth)) if args.depth else None
    block = markdown(runs, depth)
    print(block)
    if args.write_results:
        completed = {board: len([r for r in group if not failed(r)]) for board, group in by_board(runs).items()}
        single = [board for board, count in completed.items() if count == 1]
        if single or not any(count >= 2 for count in completed.values()):
            raise SystemExit(
                "refusing to write results: need at least two completed runs on a board to show spread "
                f"(completed runs: {completed})"
            )
        write_results(args.write_results, block)
        print(f"\nwrote {args.write_results}", file=sys.stderr)


if __name__ == "__main__":
    main()
