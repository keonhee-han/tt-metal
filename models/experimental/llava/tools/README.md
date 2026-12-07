# Profiling and evaluation tools for MoE-LLaVA

Two scripts for measuring the demo yourself, and one that combines their saved runs. Neither changes the demo or the model code.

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
- time to first token, from the start of the request, split by stage with percentages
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
MESH_DEVICE=N150 python models/experimental/llava/tools/eval_clip_depth.py --image /path/to/image.jpg --also-random --out clip_depth.json
```

`--also-random` runs the real image and a seeded random input on the same encoder and prints the two
curves side by side, with the average growth in relative error per block.

- `--depths 1,4,8,12,16,20,23` chooses how many blocks to run (23 is what the demo uses).
- The device is reopened for every depth, so it is slow but does not accumulate memory.
- The difference between the real image and the random input is itself a result.

## 3. Several runs into one table: `summarize_runs.py`

Every saved file records the commit, whether the tree was dirty, the time, the board and the image
(name and SHA-256). `summarize_runs.py` combines several profiler runs and reports median, minimum,
maximum and run count, for all runs and without the first (warm-up) run. It warns if the runs mix
commits, boards or images. It needs no device.

```bash
python models/experimental/llava/tools/summarize_runs.py profile_n150_*.json --depth clip_depth.json
```

Add `--write-results models/experimental/llava/tools/RESULTS.md` to write the table into
`RESULTS.md`. It refuses with fewer than two runs.

## What each output reports

| Output | Where |
|---|---|
| Board, commit, dirty flag, image, time of the run | `metadata` in every saved file; first line of the summary table |
| Number of runs and their spread | `summarize_runs.py`: median, min, max, n |
| Warm-up effect | `summarize_runs.py`: the "without the first run" column |
| Time to first token and its stages | `profile_demo.py`: by stage, with percentages |
| Prefill time and number of chunks | `profile_demo.py`: prefill line |
| Decode speed | `profile_demo.py`: step time with and without the first step; tokens/s uses the median without it |
| PCC and relative error per depth | `eval_clip_depth.py`: one row per depth |
| Growth of the error with depth | `eval_clip_depth.py`: growth per block |
| Real image against random input | `eval_clip_depth.py --also-random`: the two curves side by side |

Per-step totals are wall clock and include the readback, so they reflect device time. The split
inside a step is host-side only.

Not reported: per-op time, a memory-bandwidth limit for the model, and anything about two chips
unless the scripts are run there.

## Not included

- Token-level evaluation of the language model (teacher-forced top-1/top-5 against the CPU
  reference). `models/ttt_compat/demo/simple_text_demo.py` has the `TokenAccuracy` helper to build on.
- Decode tracing. The timing here tells you how slow a step is, not which op is slow.
