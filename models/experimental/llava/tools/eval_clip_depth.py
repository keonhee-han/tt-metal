# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PCC of the TTNN CLIP encoder against PyTorch as a function of depth.

The existing tests compare only the final output (after 23 blocks). This runs the device encoder to
several depths and compares each with the matching PyTorch hidden state, so you can see whether the
error grows steadily or jumps at one block. The device is reopened for every depth to free memory.

    MESH_DEVICE=N150 python models/experimental/llava/tools/eval_clip_depth.py --image /path/to/image.jpg
    MESH_DEVICE=N150 python models/experimental/llava/tools/eval_clip_depth.py --seed 0   # seeded random input

Written without access to a board: untested on hardware.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch

NUM_LAYERS = 24


def pcc(a, b):
    a = a.flatten().double() - a.double().mean()
    b = b.flatten().double() - b.double().mean()
    return float((a @ b) / (a.norm() * b.norm()))


def rel_err(test, ref):
    return float((test.double() - ref.double()).norm() / ref.double().norm())


def load_input(args):
    if args.image:
        from models.experimental.llava.demo.demo_utils import preprocess_image

        return preprocess_image(args.image, resolution=336), f"image {args.image}"
    torch.manual_seed(args.seed)
    return torch.randn(1, 3, 336, 336), f"random input, seed {args.seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=None, help="Image file. Without it a seeded random tensor is used")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--depths", default="1,4,8,12,16,20,23", help="Number of blocks to run, comma separated")
    parser.add_argument("--out", default=None, help="Write results to this JSON file")
    args = parser.parse_args()
    depths = [int(d) for d in args.depths.split(",")]
    assert all(1 <= d <= NUM_LAYERS for d in depths), f"depths must be between 1 and {NUM_LAYERS}"

    import ttnn
    from models.experimental.llava.reference.llava_reference import create_clip_encoder as create_reference
    from models.experimental.llava.tt.model_config import VisionModelArgs
    from models.experimental.llava.tt.vision_encoders.clip_encoder import CLIPVisionEncoder

    model_name = os.environ.get("HF_MODEL", "openai/clip-vit-large-patch14-336")
    reference = create_reference(model_name=model_name, device="cpu")
    state_dict = reference.vision_model.state_dict()
    pixels, input_desc = load_input(args)

    with torch.no_grad():
        hidden = reference.vision_model(pixels.to(dtype=reference.dtype), output_hidden_states=True).hidden_states
    # hidden[k] is the output after k blocks (hidden[0] is the embedding output). Drop the class token,
    # as the device encoder does.
    targets = {d: hidden[d][:, 1:].float() for d in depths}

    cache_root = Path(os.environ.get("TT_METAL_CACHE_PATH", Path.home() / ".cache" / "tt-metal"))
    cache = cache_root / "models" / "llava" / "clip"
    cache.mkdir(parents=True, exist_ok=True)
    mesh_shape = (1, 1) if os.environ.get("MESH_DEVICE", "N300") == "N150" else (1, 2)

    rows = []
    for depth in depths:
        mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(*mesh_shape))
        try:
            vision_args = VisionModelArgs(mesh_device=mesh_device, max_batch_size=1)
            # The encoder runs NUM_LAYERS + 1 + select_layer blocks.
            encoder = CLIPVisionEncoder(vision_args, state_dict, cache, select_layer=depth - NUM_LAYERS - 1)
            out = ttnn.to_torch(ttnn.get_device_tensors(encoder(pixels))[0]).float()
        finally:
            ttnn.close_mesh_device(mesh_device)
        ref = targets[depth]
        assert out.shape == ref.shape, f"depth {depth}: device {tuple(out.shape)} vs reference {tuple(ref.shape)}"
        p, r = pcc(out, ref), rel_err(out, ref)
        rows.append({"blocks": depth, "pcc": p, "rel_err": r, "implied_rel_err": math.sqrt(max(1 / p**2 - 1, 0.0))})
        print(f"blocks {depth:2d}: PCC {p:.6f}  relative error {r:.4f}")

    print(f"\nInput: {input_desc}; mesh {mesh_shape}; model {model_name}")
    print("blocks |    PCC   | rel. error | error implied by PCC")
    for row in rows:
        print(f"  {row['blocks']:2d}   | {row['pcc']:.6f} |   {row['rel_err']:.4f}   |   {row['implied_rel_err']:.4f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"input": input_desc, "mesh": mesh_shape, "model": model_name, "rows": rows}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
