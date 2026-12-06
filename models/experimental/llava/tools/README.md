# Profiling and evaluation tools for MoE-LLaVA

Two scripts for measuring the demo yourself. Neither changes the demo or the model code.

**Both were written without access to a board and have not been run on hardware.** Expect to fix
small things on first use. The timing logic is covered by a CPU-only test:

```bash
pytest models/experimental/llava/tests/test_profile_timing.py
```

## 1. Stage timing: `profile_demo.py`

Wraps the demo's own methods with wall-clock timers, runs the demo unchanged, and prints:

- vision time, host embedding prep, device reopen
- language-model build and weight load
- prefill time and number of chunks
- time to first token, from the start of the request
- decode time per step (median, mean, min, max) and tokens per second
- where the host blocks inside a decode step (prepare, forward dispatch, readback)

Everything after `--` is passed to the demo.

```bash
MESH_DEVICE=N150 python models/experimental/llava/tools/profile_demo.py --out profile_n150.json -- \
  --llm-backbone qwen-moe --use-ttnn-llm --image /path/to/image.jpg --max-tokens 24
```

```bash
MESH_DEVICE=N300 python models/experimental/llava/tools/profile_demo.py --out profile_n300.json -- \
  --llm-backbone qwen-moe --use-ttnn-llm --image /path/to/image.jpg --max-tokens 24
```

How to read it:

- Run it twice and keep the second run. The first includes kernel compilation and weight caching.
- The first decode step is reported separately for the same reason.
- Device work is asynchronous. A forward call returns when the work is queued; the wait shows up in
  the readback. Per-step totals are reliable. The split inside a step shows where the host blocks,
  not where the device spends time. For a per-op view use the tt-metal profiler.
- The vision time includes the CPU reference pass the demo runs to compute its CLIP PCC.

## 2. Accuracy against depth: `eval_clip_depth.py`

The existing tests compare CLIP only at the final output. This runs the device encoder to several
depths and compares each with the matching PyTorch hidden state (class token dropped), printing PCC
and relative error per depth. It shows whether the error grows steadily or jumps at one block.

```bash
MESH_DEVICE=N150 python models/experimental/llava/tools/eval_clip_depth.py --image /path/to/image.jpg --out clip_depth_image.json
```

```bash
MESH_DEVICE=N150 python models/experimental/llava/tools/eval_clip_depth.py --seed 0 --out clip_depth_random.json
```

- `--depths 1,4,8,12,16,20,23` chooses how many blocks to run (23 is what the demo uses).
- The device is reopened for every depth, so it is slow but does not accumulate memory.
- Run it on a real image and on the seeded random input: the difference between the two is a result.

## Not included

- Token-level evaluation of the language model (teacher-forced top-1/top-5 against the CPU
  reference). `models/ttt_compat/demo/simple_text_demo.py` has the `TokenAccuracy` helper to build on.
- Decode tracing. The timing here tells you how slow a step is, not which op is slow.
