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
    assert "time to first token" in timing.format_summary(s)


def test_summary_with_no_events():
    s = timing.summarize(timing.Recorder())
    assert s["time_to_first_token_s"] is None and s["decode_steps"] == 0
    timing.format_summary(s)
