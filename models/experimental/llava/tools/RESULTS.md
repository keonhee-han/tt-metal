# Measured results

Nothing in the measured block below is typed by hand. It is written by `summarize_runs.py` from the
JSON files the two scripts save, and it stays empty until they have been run on a board.

## How to fill it

Profile both boards, three runs each (the first run on a board is warm-up). An n300 card can do both:
n150 uses one of its two chips.

```bash
python models/experimental/llava/tools/profile_boards.py --devices n150 n300 --runs 3 --out-dir profiles -- --llm-backbone qwen-moe --use-ttnn-llm --image /path/to/image.jpg --max-tokens 24
```

With one chip only, use `--devices n150`. Then the depth curves:

```bash
python models/experimental/llava/tools/eval_clip_depth.py --device n150 --image /path/to/image.jpg --also-random --out clip_depth.json
```

Then write the table:

```bash
python models/experimental/llava/tools/summarize_runs.py profiles/profile_*.json --depth clip_depth.json --write-results models/experimental/llava/tools/RESULTS.md
```

## Measured

<!-- BEGIN MEASURED -->
Not measured yet.
<!-- END MEASURED -->
