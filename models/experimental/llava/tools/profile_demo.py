# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Time the stages of the MoE-LLaVA demo without changing the demo.

Wraps the demo's own methods with wall-clock timers, runs the demo unchanged, and prints time to
first token, per-step decode time and tokens per second. All arguments after `--` go to the demo.

    python models/experimental/llava/tools/profile_demo.py --device n150 --out profile_n150.json -- \\
        --llm-backbone qwen-moe --use-ttnn-llm --image /path/to/image.jpg --max-tokens 24

If the run fails (for example in prefill on two chips), the stages reached so far and the error are
still printed and saved.

Written without access to a board: untested on hardware. Run it twice and keep the second run; the
first includes kernel compilation and weight caching.
"""

import argparse
import json
import os
import runpy
import sys

from models.experimental.llava.tools.timing import Recorder, format_summary, last_stage, run_metadata, summarize


def install(rec):
    """Patch the timers in. Returns the list of hooks that could not be installed."""
    from models.experimental.llava.tt.llava_model import LlavaModel
    from models.experimental.llava.tt.llm_wrapper import LlavaLlmTransformer

    missing = []
    for name, label in (
        ("_forward_single", "request"),
        ("_encode_vision", "vision"),
        ("_prepare_multimodal_embeddings", "embed_prep"),
        ("_open_device", "device_open"),
        ("_run_llm", "llm"),
    ):
        if not rec.wrap(LlavaModel, name, label):
            missing.append(f"LlavaModel.{name}")

    for name, label in (
        ("ttnn_prefill_forward", "prefill_forward"),
        ("process_output_prefill", "prefill_readout"),
        ("prepare_inputs_decode", "decode_prepare"),
        ("ttnn_decode_forward", "decode_forward"),
        ("process_output_decode", "decode_readout"),
    ):
        # Wrap on the class that actually defines the method (the subclass or one of its bases).
        owner = next((c for c in LlavaLlmTransformer.__mro__ if name in vars(c)), None)
        if owner is None or not rec.wrap(owner, name, label):
            missing.append(f"Transformer.{name}")
    return missing


def main():
    full_args = sys.argv[1:]
    argv = list(full_args)
    demo_args = []
    if "--" in argv:
        split = argv.index("--")
        argv, demo_args = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="Write the summary and raw events to this JSON file")
    parser.add_argument(
        "--device",
        choices=["n150", "n300"],
        default=None,
        help="Board to run on: n150 is one chip, n300 is two. Sets MESH_DEVICE. Default: MESH_DEVICE, else n300",
    )
    args = parser.parse_args(argv)
    if args.device:
        os.environ["MESH_DEVICE"] = args.device.upper()
    os.environ.setdefault("MESH_DEVICE", "N300")  # the demo's own default, made explicit for the record

    rec = Recorder()
    missing = install(rec)
    if missing:
        print(f"[profile] could not hook: {', '.join(missing)}", file=sys.stderr)

    sys.argv = ["demo_llava_full.py"] + demo_args
    error = None
    try:
        runpy.run_module("models.experimental.llava.demo.demo_llava_full", run_name="__main__")
    except BaseException as exc:  # record what failed, then let it propagate
        error = {"type": type(exc).__name__, "message": str(exc)[:2000], "last_stage": last_stage(rec)}
        raise
    finally:
        summary = summarize(rec)
        summary["mesh_device"] = os.environ["MESH_DEVICE"]
        summary["error"] = error
        summary["demo_args"] = demo_args
        image = demo_args[demo_args.index("--image") + 1] if "--image" in demo_args[:-1] else None
        metadata = run_metadata(script_args=full_args, image_path=image)
        print("\n" + format_summary(summary))
        if error:
            print(f"[profile] run FAILED in stage '{error['last_stage']}': {error['type']}: {error['message'][:300]}")
        state = f"commit {metadata['git_commit']} (dirty: {metadata['git_dirty']})"
        print(f"[profile] {state}, {metadata['timestamp_utc']}")
        if args.out:
            with open(args.out, "w") as f:
                json.dump({"metadata": metadata, "summary": summary, "events": rec.events}, f, indent=2)
            print(f"[profile] wrote {args.out}")


if __name__ == "__main__":
    main()
