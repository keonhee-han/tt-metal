# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PCC of the TTNN CLIP encoder against PyTorch as a function of depth.

The existing tests compare only the final output (after 23 blocks). This runs the device encoder to
several depths and compares each with the matching PyTorch hidden state, so you can see whether the
error grows steadily or jumps at one block. The device is reopened for every depth to free memory.

    python models/experimental/llava/tools/eval_clip_depth.py --device n150 \\
        --image /path/to/image.jpg --also-random --out clip_depth_n150.json
    python models/experimental/llava/tools/eval_clip_depth.py --device n300 --seed 0   # random input only

The vision encoder is replicated on two chips, not split, so n150 and n300 should agree closely.

Written without access to a board: untested on hardware.
"""

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location("llava_timing", Path(__file__).parent / "timing.py")
_timing = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_timing)

NUM_LAYERS = 24


def pcc(a, b):
    a = a.flatten().double() - a.double().mean()
    b = b.flatten().double() - b.double().mean()
    return float((a @ b) / (a.norm() * b.norm()))


def rel_err(test, ref):
    return float((test.double() - ref.double()).norm() / ref.double().norm())


def growth_per_block(rows):
    """Average increase in relative error per block between the first and last measured depth."""
    if len(rows) < 2 or rows[-1]["blocks"] == rows[0]["blocks"]:
        return None
    return (rows[-1]["rel_err"] - rows[0]["rel_err"]) / (rows[-1]["blocks"] - rows[0]["blocks"])


def format_curves(depths, curves):
    names = [c["input"] for c in curves]
    lines = ["blocks | " + " | ".join(f"PCC / rel. error ({n})" for n in names)]
    for i, blocks in enumerate(depths):
        cells = " | ".join(f"{c['rows'][i]['pcc']:.6f} / {c['rows'][i]['rel_err']:.4f}" for c in curves)
        lines.append(f"  {blocks:2d}   | {cells}")
    for curve in curves:
        slope = growth_per_block(curve["rows"])
        if slope is not None:
            lines.append(f"{curve['input']}: relative error grows by {slope:+.4f} per block on average")
    if len(curves) == 2:
        last = [c["rows"][-1]["rel_err"] for c in curves]
        lines.append(f"at the last depth: {names[0]} {last[0]:.4f} against {names[1]} {last[1]:.4f}")
    return "\n".join(lines)


def load_inputs(args):
    inputs = []
    if args.image:
        from models.experimental.llava.demo.demo_utils import preprocess_image

        inputs.append(("real image", preprocess_image(args.image, resolution=336)))
    if args.also_random or not args.image:
        torch.manual_seed(args.seed)
        inputs.append((f"random, seed {args.seed}", torch.randn(1, 3, 336, 336)))
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=None, help="Image file. Without it a seeded random tensor is used")
    parser.add_argument("--also-random", action="store_true", help="With --image: also run the seeded random input")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--depths", default="1,4,8,12,16,20,23", help="Number of blocks to run, comma separated")
    parser.add_argument("--out", default=None, help="Write results to this JSON file")
    parser.add_argument(
        "--device",
        choices=["n150", "n300"],
        default=None,
        help="Board to run on: n150 is one chip, n300 is two. Sets MESH_DEVICE. Default: MESH_DEVICE, else n300",
    )
    args = parser.parse_args()
    if args.device:
        os.environ["MESH_DEVICE"] = args.device.upper()
    os.environ.setdefault("MESH_DEVICE", "N300")
    depths = [int(d) for d in args.depths.split(",")]
    assert all(1 <= d <= NUM_LAYERS for d in depths), f"depths must be between 1 and {NUM_LAYERS}"

    import ttnn
    from models.experimental.llava.reference.llava_reference import create_clip_encoder as create_reference
    from models.experimental.llava.tt.model_config import VisionModelArgs
    from models.experimental.llava.tt.vision_encoders.clip_encoder import CLIPVisionEncoder

    model_name = os.environ.get("HF_MODEL", "openai/clip-vit-large-patch14-336")
    reference = create_reference(model_name=model_name, device="cpu")
    state_dict = reference.vision_model.state_dict()
    inputs = load_inputs(args)

    # hidden[k] is the output after k blocks (hidden[0] is the embedding output). Drop the class token,
    # as the device encoder does.
    targets = []
    with torch.no_grad():
        for _, pixels in inputs:
            hidden = reference.vision_model(pixels.to(dtype=reference.dtype), output_hidden_states=True).hidden_states
            targets.append({d: hidden[d][:, 1:].float() for d in depths})

    cache_root = Path(os.environ.get("TT_METAL_CACHE_PATH", Path.home() / ".cache" / "tt-metal"))
    cache = cache_root / "models" / "llava" / "clip"
    cache.mkdir(parents=True, exist_ok=True)
    mesh_shape = (1, 1) if os.environ.get("MESH_DEVICE", "N300") == "N150" else (1, 2)

    curves = [{"input": name, "rows": []} for name, _ in inputs]
    for depth in depths:
        mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(*mesh_shape))
        try:
            vision_args = VisionModelArgs(mesh_device=mesh_device, max_batch_size=1)
            # The encoder runs NUM_LAYERS + 1 + select_layer blocks.
            encoder = CLIPVisionEncoder(vision_args, state_dict, cache, select_layer=depth - NUM_LAYERS - 1)
            outputs = [ttnn.to_torch(ttnn.get_device_tensors(encoder(pixels))[0]).float() for _, pixels in inputs]
        finally:
            ttnn.close_mesh_device(mesh_device)
        for curve, out, target in zip(curves, outputs, targets):
            ref = target[depth]
            assert out.shape == ref.shape, f"depth {depth}: device {tuple(out.shape)} vs reference {tuple(ref.shape)}"
            p, r = pcc(out, ref), rel_err(out, ref)
            implied = math.sqrt(max(1 / p**2 - 1, 0.0))
            curve["rows"].append({"blocks": depth, "pcc": p, "rel_err": r, "implied_rel_err": implied})
            print(f"blocks {depth:2d}, {curve['input']}: PCC {p:.6f}  relative error {r:.4f}")

    print(f"\nMesh {mesh_shape}; model {model_name}")
    print(format_curves(depths, curves))
    if args.out:
        result = {
            "metadata": _timing.run_metadata(script_args=sys.argv[1:], image_path=args.image),
            "mesh": mesh_shape,
            "model": model_name,
            "depths": depths,
            "curves": curves,
        }
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
