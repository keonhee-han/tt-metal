# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Wall-clock recorder used by profile_demo.py. Pure Python, no ttnn import, so it can be tested on CPU.

Device calls are asynchronous: a forward call returns once the work is queued, and the wait happens in
the call that reads the result back to the host. Per-call times therefore show where the host blocks,
not where the device spends its time. Per-step totals are reliable; the split inside a step is not.
"""

import functools
import hashlib
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone


class Recorder:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.events = []  # (label, start, end)

    def wrap(self, cls, name, label=None):
        """Replace cls.name with a timed version. Returns False when cls does not define name itself."""
        if name not in vars(cls):
            return False
        original = vars(cls)[name]
        label = label or name
        recorder = self

        @functools.wraps(original)
        def timed(*args, **kwargs):
            start = recorder.clock()
            try:
                return original(*args, **kwargs)
            finally:
                recorder.events.append((label, start, recorder.clock()))

        setattr(cls, name, timed)
        return True

    def of(self, label):
        return [(s, e) for (l, s, e) in self.events if l == label]

    def total(self, label):
        return sum(e - s for s, e in self.of(label))


def _git(*args):
    try:
        out = subprocess.run(("git",) + args, capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def run_metadata(script_args=None, image_path=None):
    """What a saved result needs so someone else can tell which run it was. No hostname or user name."""
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None,
        "mesh_device": os.environ.get("MESH_DEVICE"),
        "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "script_args": list(script_args or []),
        "image_name": None,
        "image_sha256": None,
    }
    status = _git("status", "--porcelain")
    if status is not None:
        meta["git_dirty"] = bool(status)
    if image_path and os.path.isfile(image_path):
        digest = hashlib.sha256()
        with open(image_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        meta["image_name"] = os.path.basename(image_path)
        meta["image_sha256"] = digest.hexdigest()
    return meta


def last_stage(rec):
    """Label of the most recently started event: where a failed run got to."""
    if not rec.events:
        return None
    return max(rec.events, key=lambda event: event[1])[0]


def _stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean_s": statistics.fmean(values),
        "median_s": statistics.median(values),
        "min_s": ordered[0],
        "max_s": ordered[-1],
    }


def summarize(rec):
    """Turn recorded events into stage times. Every field is None when its events are missing."""
    out = {}
    request = rec.of("request")
    vision = rec.of("vision")
    llm = rec.of("llm")
    prefill_fwd = rec.of("prefill_forward")
    prefill_out = rec.of("prefill_readout")
    dec_prep = rec.of("decode_prepare")
    dec_fwd = rec.of("decode_forward")
    dec_out = rec.of("decode_readout")

    t0 = request[0][0] if request else (vision[0][0] if vision else None)
    out["vision_s"] = rec.total("vision") if vision else None
    out["embed_prep_s"] = rec.total("embed_prep") if rec.of("embed_prep") else None
    out["device_reopen_s"] = rec.total("device_open") if rec.of("device_open") else None
    out["llm_total_s"] = rec.total("llm") if llm else None
    # Model build + weight load: from entering the LLM stage to the first prefill call.
    out["llm_load_s"] = (prefill_fwd[0][0] - llm[0][0]) if (llm and prefill_fwd) else None
    out["prefill_chunks"] = len(prefill_fwd)
    first_token_at = prefill_out[-1][1] if prefill_out else None
    out["prefill_s"] = (first_token_at - prefill_fwd[0][0]) if (prefill_fwd and first_token_at) else None
    out["time_to_first_token_s"] = (first_token_at - t0) if (t0 is not None and first_token_at) else None
    out["first_token_breakdown"] = _first_token_breakdown(rec, out, llm, prefill_fwd)

    # One decode step = from one decode_prepare start to the next (or to the end of the last readout).
    steps = []
    for i, (start, _) in enumerate(dec_prep):
        if i + 1 < len(dec_prep):
            steps.append(dec_prep[i + 1][0] - start)
        elif i < len(dec_out):
            steps.append(dec_out[i][1] - start)
    out["decode_steps"] = len(steps)
    out["decode_step"] = _stats(steps)
    # The first step usually includes kernel compilation; report steady state without it.
    out["decode_step_excluding_first"] = _stats(steps[1:])
    steady = out["decode_step_excluding_first"] or out["decode_step"]
    out["decode_tokens_per_s"] = (1.0 / steady["median_s"]) if steady and steady["median_s"] > 0 else None
    out["decode_host_split"] = {
        "prepare": _stats([e - s for s, e in dec_prep]),
        "forward_dispatch": _stats([e - s for s, e in dec_fwd]),
        "readback": _stats([e - s for s, e in dec_out]),
    }
    return out


def _first_token_breakdown(rec, out, llm, prefill_fwd):
    """Split time to first token into stages that do not overlap, each with its share of the total."""
    total = out["time_to_first_token_s"]
    if not total or out["llm_load_s"] is None:
        return None
    # The device is reopened inside the LLM stage, before the first prefill call. Count it once.
    window = (llm[0][0], prefill_fwd[0][0])
    reopen_in_llm = sum(e - s for s, e in rec.of("device_open") if window[0] <= s < window[1])
    stages = [
        ("vision", out["vision_s"] or 0.0),
        ("host embedding prep", out["embed_prep_s"] or 0.0),
        ("device reopen", reopen_in_llm),
        ("model build and weight load", out["llm_load_s"] - reopen_in_llm),
        ("prefill", out["prefill_s"] or 0.0),
    ]
    stages.append(("other", total - sum(seconds for _, seconds in stages)))
    return [{"stage": name, "seconds": seconds, "percent": 100.0 * seconds / total} for name, seconds in stages]


def format_summary(summary):
    def sec(value):
        return "n/a" if value is None else f"{value:8.3f} s"

    lines = [
        "Stage times (wall clock, host side)",
        f"  vision (CLIP + projector + PCC reference): {sec(summary['vision_s'])}",
        f"  host embedding prep:                       {sec(summary['embed_prep_s'])}",
        f"  device reopen:                             {sec(summary['device_reopen_s'])}",
        f"  LLM build + weight load:                   {sec(summary['llm_load_s'])}",
        f"  prefill ({summary['prefill_chunks']} chunks):                        {sec(summary['prefill_s'])}",
        f"  time to first token (from request start):  {sec(summary['time_to_first_token_s'])}",
    ]
    if summary.get("first_token_breakdown"):
        lines.append("  time to first token, by stage:")
        for row in summary["first_token_breakdown"]:
            lines.append(f"    {row['stage']:28s} {row['seconds']:8.3f} s  {row['percent']:5.1f}%")
    titles = (("decode_step", "decode step, all"), ("decode_step_excluding_first", "decode step, without the first"))
    for key, title in titles:
        stats = summary[key]
        if stats:
            lines.append(
                f"  {title}: median {stats['median_s']:.3f} s, mean {stats['mean_s']:.3f} s, "
                f"min {stats['min_s']:.3f} s, max {stats['max_s']:.3f} s over {stats['count']} steps"
            )
    if summary["decode_tokens_per_s"]:
        lines.append(f"  decode throughput (median steady step):    {summary['decode_tokens_per_s']:.2f} tokens/s")
    split = summary["decode_host_split"]
    if split["prepare"]:
        lines.append("  where the host blocks inside a decode step (median):")
        for name in ("prepare", "forward_dispatch", "readback"):
            if split[name]:
                lines.append(f"    {name:17s} {split[name]['median_s']:.3f} s")
        lines.append("  (device work is asynchronous: the readback time includes waiting for the device)")
    return "\n".join(lines)
