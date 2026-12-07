# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only test of the profiling recorder (tools/timing.py). Needs no device.

pytest models/experimental/llava/tests/test_profile_timing.py
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("llava_timing", Path(__file__).parent.parent / "tools" / "timing.py")
timing = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(timing)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_recorder_and_summary():
    clock = FakeClock()
    rec = timing.Recorder(clock=clock)

    def step(seconds):
        clock.now += seconds

    class Base:
        def prefill(self):
            step(2.0)

        def readout(self):
            step(0.5)

        def prepare(self):
            step(0.1)

        def forward(self):
            step(0.2)

        def decode_out(self):
            step(0.3)

    class Model(Base):
        def request(self):
            step(1.0)  # vision and setup before the LLM stage
            self.llm()

        def llm(self):
            step(4.0)  # model load
            for _ in range(2):
                self.prefill()
            self.readout()
            for _ in range(3):
                self.prepare()
                self.forward()
                self.decode_out()

    assert rec.wrap(Model, "request", "request")
    assert rec.wrap(Model, "llm", "llm")
    assert not rec.wrap(Model, "prefill", "prefill_forward")  # defined on Base, not Model
    for name, label in (
        ("prefill", "prefill_forward"),
        ("readout", "prefill_readout"),
        ("prepare", "decode_prepare"),
        ("forward", "decode_forward"),
        ("decode_out", "decode_readout"),
    ):
        assert rec.wrap(Base, name, label)

    Model().request()
    s = timing.summarize(rec)

    assert abs(s["llm_load_s"] - 4.0) < 1e-9
    assert s["prefill_chunks"] == 2
    assert abs(s["prefill_s"] - 4.5) < 1e-9
    assert abs(s["time_to_first_token_s"] - 9.5) < 1e-9
    assert s["decode_steps"] == 3
    assert abs(s["decode_step"]["median_s"] - 0.6) < 1e-9
    assert abs(s["decode_tokens_per_s"] - 1 / 0.6) < 1e-9
    assert abs(s["decode_host_split"]["readback"]["median_s"] - 0.3) < 1e-9
    breakdown = {row["stage"]: row for row in s["first_token_breakdown"]}
    assert abs(breakdown["model build and weight load"]["seconds"] - 4.0) < 1e-9
    assert abs(breakdown["prefill"]["seconds"] - 4.5) < 1e-9
    assert abs(breakdown["other"]["seconds"] - 1.0) < 1e-9  # the untimed second before the LLM stage
    assert abs(sum(row["percent"] for row in s["first_token_breakdown"]) - 100.0) < 1e-6
    assert "time to first token" in timing.format_summary(s)


def test_summary_with_no_events():
    s = timing.summarize(timing.Recorder())
    assert s["time_to_first_token_s"] is None and s["decode_steps"] == 0
    timing.format_summary(s)


def test_run_metadata_shape(tmp_path):
    image = tmp_path / "picture.bin"
    image.write_bytes(b"abc")
    meta = timing.run_metadata(script_args=["--out", "x.json"], image_path=str(image))
    assert meta["image_name"] == "picture.bin"
    assert meta["image_sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert meta["script_args"] == ["--out", "x.json"]
    assert meta["timestamp_utc"].endswith("Z")
    assert set(meta) >= {"git_commit", "git_dirty", "mesh_device", "platform"}


def _load_tool(name):
    path = Path(__file__).parent.parent / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"llava_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_run(path, stamp, ttft, step, commit="abc", board="N150", error=None):
    import json

    summary = {
        "time_to_first_token_s": ttft,
        "vision_s": 1.0,
        "llm_load_s": ttft - 3.0,
        "prefill_s": 2.0,
        "decode_step": {"median_s": step},
        "decode_step_excluding_first": {"median_s": step},
        "decode_tokens_per_s": 1.0 / step,
        "error": error,
    }
    meta = {"timestamp_utc": stamp, "git_commit": commit, "mesh_device": board, "image_sha256": "x", "git_dirty": False}
    path.write_text(json.dumps({"metadata": meta, "summary": summary, "events": []}))


def test_last_stage():
    rec = timing.Recorder()
    assert timing.last_stage(rec) is None
    rec.events += [("vision", 0.0, 1.0), ("prefill_forward", 5.0, 6.0), ("llm", 2.0, 9.0)]
    assert timing.last_stage(rec) == "prefill_forward"


def test_summarize_runs_one_board(tmp_path):
    sr = _load_tool("summarize_runs")
    paths = []
    for i, (ttft, step) in enumerate([(30.0, 0.5), (17.0, 0.25), (19.0, 0.2)]):
        path = tmp_path / f"run{i}.json"
        _write_run(path, f"2026-01-0{i + 1}T00:00:00Z", ttft, step)
        paths.append(path)
    runs = sr.load_runs(reversed(paths))  # order must come from the timestamps, not the arguments
    assert [r["summary"]["time_to_first_token_s"] for r in runs] == [30.0, 17.0, 19.0]
    rows = {row["title"]: row for row in sr.table(runs)}
    assert rows["Time to first token"]["all"]["median_s"] == 19.0
    assert rows["Time to first token"]["warm"]["median_s"] == 18.0  # first (warm-up) run left out
    assert rows["Time to first token"]["warm"]["count"] == 2
    assert not sr.consistency_warnings(runs)

    results = tmp_path / "RESULTS.md"
    results.write_text(f"intro\n{sr.BEGIN}\nold\n{sr.END}\ntail\n")
    sr.main([str(p) for p in paths] + ["--write-results", str(results)])
    text = results.read_text()
    assert "old" not in text and "Time to first token" in text and text.endswith("tail\n")
    assert "N300 against N150" not in text  # only one board present


def test_summarize_runs_two_boards_and_failure(tmp_path):
    sr = _load_tool("summarize_runs")
    paths = []
    specs = [
        ("N150", "2026-01-01T00:00:00Z", 30.0, 0.50, None),
        ("N150", "2026-01-02T00:00:00Z", 20.0, 0.40, None),
        ("N150", "2026-01-03T00:00:00Z", 20.0, 0.40, None),
        ("N300", "2026-01-04T00:00:00Z", 40.0, 0.50, None),
        ("N300", "2026-01-05T00:00:00Z", 10.0, 0.25, None),
        ("N300", "2026-01-06T00:00:00Z", 10.0, 0.25, None),
        ("N300", "2026-01-07T00:00:00Z", 1.0, 9.0, {"type": "RuntimeError", "message": "boom", "last_stage": "llm"}),
    ]
    for i, (board, stamp, ttft, step, error) in enumerate(specs):
        path = tmp_path / f"run{i}.json"
        _write_run(path, stamp, ttft, step, board=board, error=error)
        paths.append(path)
    runs = sr.load_runs(paths)
    groups = sr.by_board(runs)
    assert list(groups) == ["N150", "N300"] and len(groups["N300"]) == 4
    tables = {board: sr.table(group) for board, group in groups.items()}
    compared = {row["title"]: row for row in sr.comparison(tables)}
    assert abs(compared["Time to first token"]["speedup"] - 2.0) < 1e-9  # 20 s against 10 s
    assert abs(compared["Decode throughput"]["speedup"] - 1.6) < 1e-9  # 2.5 against 4.0 tokens/s
    text = sr.markdown(runs)
    assert "N300 against N150" in text and "3 completed run(s) of 4" in text
    assert "stopped in stage `llm`" in text  # the failed run is listed and left out of the figures


def test_summarize_runs_refuses_single_run_and_flags_mixed_commits(tmp_path):
    import pytest

    sr = _load_tool("summarize_runs")
    one = tmp_path / "one.json"
    _write_run(one, "2026-01-01T00:00:00Z", 17.0, 0.25)
    results = tmp_path / "RESULTS.md"
    results.write_text(f"{sr.BEGIN}\n{sr.END}\n")
    with pytest.raises(SystemExit):
        sr.main([str(one), "--write-results", str(results)])

    two = tmp_path / "two.json"
    _write_run(two, "2026-01-02T00:00:00Z", 18.0, 0.25, commit="def")
    assert any("commits" in w for w in sr.consistency_warnings(sr.load_runs([one, two])))


def test_profile_boards_plan_and_failure_handling(tmp_path):
    pb = _load_tool("profile_boards")
    commands = pb.plan(["n150", "n300"], 2, tmp_path, ["--image", "x.jpg"])
    assert [(d, i) for d, i, _, _ in commands] == [("n150", 1), ("n150", 2), ("n300", 1), ("n300", 2)]
    assert commands[2][3][-5:] == ["--out", str(tmp_path / "profile_n300_1.json"), "--", "--image", "x.jpg"]
    assert commands[2][3][commands[2][3].index("--device") + 1] == "n300"

    calls = []

    class Result:
        def __init__(self, code):
            self.returncode = code

    def fake_run(cmd):
        calls.append(cmd)
        if "--out" in cmd:
            out = Path(cmd[cmd.index("--out") + 1])
            out.write_text("{}")
            return Result(1 if "n300" in out.name else 0)  # two-chip runs fail but still leave a file
        return Result(0)

    code = pb.main(
        ["--devices", "n150", "n300", "--runs", "1", "--out-dir", str(tmp_path), "--", "--image", "x"], fake_run
    )
    assert code == 0
    assert len(calls) == 3  # one run per board, then the summary; the failure did not stop the sweep
    assert calls[-1][2].endswith("summarize_runs") and len(calls[-1]) == 5
