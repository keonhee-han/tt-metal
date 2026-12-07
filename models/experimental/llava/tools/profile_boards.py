# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Profile the demo on one chip and on two, several runs each, and print the comparison.

Each run is a separate process, so a failure on one board does not stop the other and no device
state leaks between runs. Everything after `--` goes to the demo.

    python models/experimental/llava/tools/profile_boards.py --devices n150 n300 --runs 3 --out-dir profiles -- \\
        --llm-backbone qwen-moe --use-ttnn-llm --image /path/to/image.jpg --max-tokens 24

An n300 card can run both: n150 uses one of its two chips. Written without access to a board:
untested on hardware.
"""

import argparse
import subprocess
import sys
from pathlib import Path

TOOLS = "models.experimental.llava.tools"


def plan(devices, runs, out_dir, demo_args):
    """The commands to run, in order: all runs of one board, then the next."""
    commands = []
    for device in devices:
        for i in range(1, runs + 1):
            out = Path(out_dir) / f"profile_{device}_{i}.json"
            cmd = [sys.executable, "-m", f"{TOOLS}.profile_demo", "--device", device, "--out", str(out), "--"]
            commands.append((device, i, out, cmd + list(demo_args)))
    return commands


def main(argv=None, run=subprocess.run):
    argv = list(sys.argv[1:] if argv is None else argv)
    demo_args = []
    if "--" in argv:
        split = argv.index("--")
        argv, demo_args = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--devices", nargs="+", choices=["n150", "n300"], default=["n150", "n300"])
    parser.add_argument("--runs", type=int, default=3, help="Runs per board. The first is treated as warm-up")
    parser.add_argument("--out-dir", default="profiles")
    parser.add_argument("--write-results", default=None, help="Passed on to summarize_runs.py")
    args = parser.parse_args(argv)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    outputs, failures = [], []
    for device, i, out, cmd in plan(args.devices, args.runs, args.out_dir, demo_args):
        print(f"\n===== {device}, run {i} of {args.runs} =====", flush=True)
        code = run(cmd).returncode
        if out.exists():
            outputs.append(str(out))
        if code != 0:
            failures.append(f"{device} run {i} exited with code {code}")

    for failure in failures:
        print(f"[boards] {failure}")
    if not outputs:
        raise SystemExit("[boards] no run produced an output file")
    summarize = [sys.executable, "-m", f"{TOOLS}.summarize_runs"] + outputs
    if args.write_results:
        summarize += ["--write-results", args.write_results]
    print("\n===== summary =====", flush=True)
    return run(summarize).returncode


if __name__ == "__main__":
    sys.exit(main())
