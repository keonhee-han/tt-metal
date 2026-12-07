# Measured results

Nothing in the measured block below is typed by hand. It is written by `summarize_runs.py` from the
JSON files the two scripts save, and it stays empty until they have been run on a board.

## How to fill it

Run the profiler at least three times on the same board, commit and image (the first run is warm-up):

```bash
MESH_DEVICE=N150 python models/experimental/llava/tools/profile_demo.py --out profile_n150_1.json -- --llm-backbone qwen-moe --use-ttnn-llm --image /path/to/image.jpg --max-tokens 24
```

Repeat with `profile_n150_2.json` and `profile_n150_3.json`. Then the depth curves:

```bash
MESH_DEVICE=N150 python models/experimental/llava/tools/eval_clip_depth.py --image /path/to/image.jpg --also-random --out clip_depth.json
```

Then write the table:

```bash
python models/experimental/llava/tools/summarize_runs.py profile_n150_*.json --depth clip_depth.json --write-results models/experimental/llava/tools/RESULTS.md
```

## Measured

<!-- BEGIN MEASURED -->
Not measured yet.
<!-- END MEASURED -->
