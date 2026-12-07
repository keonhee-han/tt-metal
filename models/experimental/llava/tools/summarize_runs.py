# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Combine several profile_demo.py outputs and report the spread. Pure Python, no device needed.

    python models/experimental/llava/tools/summarize_runs.py profile_n150_*.json
    python models/experimental/llava/tools/summarize_runs.py profile_n150_*.json --depth clip_depth.json \\
        --write-results models/experimental/llava/tools/RESULTS.md

Runs are ordered by their timestamp. The first run normally includes kernel compilation and weight
caching, so figures are reported both for all runs and without the first.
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
        runs.append({"path": str(path), "metadata": data.get("metadata", {}), "summary": summary})
    runs.sort(key=lambda r: r["metadata"].get("timestamp_utc") or "")
    return runs


def consistency_warnings(runs):
    warnings = []
    for key, what in (("git_commit", "commits"), ("mesh_device", "boards"), ("image_sha256", "images")):
        values = {r["metadata"].get(key) for r in runs}
        if len(values) > 1:
            warnings.append(f"runs mix different {what}: {sorted(str(v) for v in values)}")
    if any(r["metadata"].get("git_dirty") for r in runs):
        warnings.append("at least one run was made with uncommitted changes")
    return warnings


def table(runs):
    rows = []
    for key, title, unit in METRICS:
        every = [r["summary"].get(key) for r in runs if r["summary"].get(key) is not None]
        warm = [r["summary"].get(key) for r in runs[1:] if r["summary"].get(key) is not None]
        rows.append({"title": title, "unit": unit, "all": _timing._stats(every), "warm": _timing._stats(warm)})
    return rows


def _cell(stats, unit):
    if not stats:
        return "n/a"
    return f"{stats['median_s']:.2f} {unit} (min {stats['min_s']:.2f}, max {stats['max_s']:.2f}, n={stats['count']})"


def markdown(runs, rows, depth=None):
    meta = runs[-1]["metadata"]
    lines = [
        f"Measured from {len(runs)} run(s). Board: {meta.get('mesh_device')}. Commit: {meta.get('git_commit')}. "
        f"Image: {meta.get('image_name')}. Last run: {meta.get('timestamp_utc')}.",
        "",
        "| Metric | All runs (median) | Without the first run (median) |",
        "|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['title']} | {_cell(row['all'], row['unit'])} | {_cell(row['warm'], row['unit'])} |")
    for warning in consistency_warnings(runs):
        lines.append(f"\nWarning: {warning}.")
    if depth:
        lines += ["", f"CLIP against depth. Board: {depth.get('mesh')}. Model: {depth.get('model')}.", ""]
        names = [c["input"] for c in depth["curves"]]
        lines.append("| Blocks | " + " | ".join(f"PCC, {n} | Rel. error, {n}" for n in names) + " |")
        lines.append("|---|" + "---|---|" * len(names))
        for i, blocks in enumerate(depth["depths"]):
            cells = " | ".join(f"{c['rows'][i]['pcc']:.4f} | {c['rows'][i]['rel_err']:.4f}" for c in depth["curves"])
            lines.append(f"| {blocks} | {cells} |")
    return "\n".join(lines)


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
    block = markdown(runs, table(runs), depth)
    print(block)
    if args.write_results:
        if len(runs) < 2:
            raise SystemExit("refusing to write results from fewer than two runs: one run cannot show spread")
        write_results(args.write_results, block)
        print(f"\nwrote {args.write_results}", file=sys.stderr)


if __name__ == "__main__":
    main()
