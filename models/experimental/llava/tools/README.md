# Profiling and evaluation tools for MoE-LLaVA

Scripts for measuring the demo on one chip (n150) and two (n300), and for combining the saved runs.
None of them changes the demo or the model code.

**Both were written without access to a board and have not been run on hardware.** Expect to fix
small things on first use. The timing logic is covered by a CPU-only test:

```bash
pytest models/experimental/llava/tests/test_profile_timing.py
```

## 1. Stage timing: `profile_demo.py` and `profile_boards.py`

`profile_demo.py` wraps the demo's own methods with wall-clock timers, runs the demo unchanged, and
prints:

- vision time, host embedding prep, device reopen
- language-model build and weight load
- prefill time and number of chunks
- time to first token, from the start of the request, split by stage with percentages
- decode time per step (median, mean, min, max) and tokens per second
- where the host blocks inside a decode step (prepare, forward dispatch, readback)

`--device n150` runs on one chip, `--device n300` on two (it sets `MESH_DEVICE`). Everything after
`--` is passed to the demo.

```bash
python models/experimental/llava/tools/profile_demo.py --device n150 --out profile_n150.json -- --llm-backbone qwen-moe --use-ttnn-llm --image /path/to/image.jpg --max-tokens 24
```

`profile_boards.py` does the whole comparison: several runs on each board, each in its own process,
then the summary with the two-chip against one-chip speed-up.

```bash
python models/experimental/llava/tools/profile_boards.py --devices n150 n300 --runs 3 --out-dir profiles -- --llm-backbone qwen-moe --use-ttnn-llm --image /path/to/image.jpg --max-tokens 24
```

How to read it:

- An n300 card can run both configurations: n150 uses one of its two chips.
- The first run on each board includes kernel compilation and weight caching. The summary reports
  figures with and without it.
- The first decode step is reported separately for the same reason.
- If a run fails, the stages it reached and the error are still saved, and the summary lists the
  failure with the stage it stopped in. A failure on one board does not stop the other.
- Device work is asynchronous. A forward call returns when the work is queued; the wait shows up in
  the readback. Per-step totals are reliable. The split inside a step shows where the host blocks,
  not where the device spends time. For a per-op view use the tt-metal profiler.
- The vision time includes the CPU reference pass the demo runs to compute its CLIP PCC.

## 2. Accuracy against depth: `eval_clip_depth.py`

The existing tests compare CLIP only at the final output. This runs the device encoder to several
depths and compares each with the matching PyTorch hidden state (class token dropped), printing PCC
and relative error per depth. It shows whether the error grows steadily or jumps at one block.

```bash
python models/experimental/llava/tools/eval_clip_depth.py --device n150 --image /path/to/image.jpg --also-random --out clip_depth.json
```

`--also-random` runs the real image and a seeded random input on the same encoder and prints the two
curves side by side, with the average growth in relative error per block.

- `--depths 1,4,8,12,16,20,23` chooses how many blocks to run (23 is what the demo uses).
- The device is reopened for every depth, so it is slow but does not accumulate memory.
- The difference between the real image and the random input is itself a result.

## 3. Several runs into one table: `summarize_runs.py`

Every saved file records the commit, whether the tree was dirty, the time, the board and the image
(name and SHA-256). `summarize_runs.py` groups profiler runs by board and reports median, minimum,
maximum and run count, for all runs and without the first (warm-up) run. With both boards present it
adds the n300 against n150 speed-up. It warns if the runs mix commits or images. It needs no device.

```bash
python models/experimental/llava/tools/summarize_runs.py profiles/profile_*.json --depth clip_depth.json
```

Add `--write-results models/experimental/llava/tools/RESULTS.md` to write the table into
`RESULTS.md`. It refuses unless a board has at least two completed runs.

## What each output reports

| Output | Where |
|---|---|
| Board, commit, dirty flag, image, time of the run | `metadata` in every saved file; first line of the summary table |
| Number of runs and their spread, per board | `summarize_runs.py`: median, min, max, n |
| Two chips against one | `summarize_runs.py`: N300 against N150 table with the speed-up |
| Where a failed run stopped | `error` in the saved file; listed in the summary |
| Warm-up effect | `summarize_runs.py`: the "without the first run" column |
| Time to first token and its stages | `profile_demo.py`: by stage, with percentages |
| Prefill time and number of chunks | `profile_demo.py`: prefill line |
| Decode speed | `profile_demo.py`: step time with and without the first step; tokens/s uses the median without it |
| PCC and relative error per depth | `eval_clip_depth.py`: one row per depth |
| Growth of the error with depth | `eval_clip_depth.py`: growth per block |
| Real image against random input | `eval_clip_depth.py --also-random`: the two curves side by side |

Per-step totals are wall clock and include the readback, so they reflect device time. The split
inside a step is host-side only.

Not reported: per-op time and a memory-bandwidth limit for the model.

## Not included

- Token-level evaluation of the language model (teacher-forced top-1/top-5 against the CPU
  reference). `models/ttt_compat/demo/simple_text_demo.py` has the `TokenAccuracy` helper to build on.
- Decode tracing. The timing here tells you how slow a step is, not which op is slow.
