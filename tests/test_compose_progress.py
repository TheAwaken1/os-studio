"""Tests for live stage progress reporting during YuE2 song composition, synthesis, and decode."""
from __future__ import annotations

import contextlib
import sys
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"
for p in (str(APP / "shims"), str(APP / "engine"), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import service  # noqa: E402
from yue2_repo.models import yue2 as yue2_model  # noqa: E402


class _FakeStage:
    def __init__(self, label, total=None, unit=None):
        self.label = label
        self.total = total
        self.unit = unit
        self.completed = 0

    def update(self, completed, total=None):
        self.completed = int(completed)
        if total is not None:
            self.total = int(total)

    def advance(self, count=1):
        self.update(self.completed + count)


class _FakePipe:
    def __init__(self):
        self.progress = False
        self.vae_core_frames = 1024
        self.generation_config = type("Cfg", (), {"ode_steps": 32})()

    @contextlib.contextmanager
    def _status(self, label, *, total=None, unit=None):
        yield _FakeStage(label, total=total, unit=unit)

    def decode(self, latents, full=False):
        with self._status("Decoding audio", total=4, unit="chunks") as st:
            for i in range(1, 5):
                st.update(i, total=4)
        return "AUDIO"

    def __call__(self, **kwargs):
        assert self.progress is True, "pipe.progress must be enabled when on_stage is supplied"
        with self._status("Planning score", unit="tokens") as st:
            for _ in range(3):
                st.advance()
        with self._status("Generating song", unit="tokens") as st:
            for _ in range(5):
                st.advance()
        with self._status("Synthesizing audio", unit="steps") as st:
            for step in range(1, 5):
                st.update(step, total=4)
        return self.decode(None)


class ComposeProgressTests(unittest.TestCase):
    def test_reporter_tracks_detail_and_clears_on_advance(self):
        rep = service.Reporter([
            ("compose", "Composing the song", 25),
            ("synth", "Synthesizing the sound", 30),
            ("decode", "Rendering the audio", 10),
        ])
        rep.start("compose")
        rep.frac(0.5)
        rep.detail("50% · 2,000 tokens")
        snap = rep.snapshot()
        self.assertEqual(snap["stage"], "compose")
        self.assertEqual(snap["detail"], "50% · 2,000 tokens")
        self.assertEqual(snap["steps"][0]["detail"], "50% · 2,000 tokens")
        self.assertAlmostEqual(snap["steps"][0]["frac"], 0.5, places=3)

        rep.start("synth")
        rep.frac(0.25)
        rep.detail("25% · 8/32 steps")
        snap2 = rep.snapshot()
        self.assertEqual(snap2["stage"], "synth")
        self.assertEqual(snap2["detail"], "25% · 8/32 steps")
        self.assertEqual(snap2["steps"][0]["state"], "done")
        self.assertEqual(snap2["steps"][0]["detail"], "")
        self.assertEqual(snap2["steps"][1]["detail"], "25% · 8/32 steps")

        rep.finish()
        snap3 = rep.snapshot()
        self.assertEqual(snap3["detail"], "")
        self.assertTrue(all(s["detail"] == "" for s in snap3["steps"]))

    def test_yue2_generate_forwards_all_stages_and_restores_pipe(self):
        pipe = _FakePipe()
        events: list[tuple] = []
        vae_events: list[tuple] = []

        orig_ctx = yue2_model.pipeline_context
        orig_flags = yue2_model.runtime_flags

        @contextlib.contextmanager
        def _noop_ctx(p):
            yield p

        @contextlib.contextmanager
        def _noop_flags():
            yield

        yue2_model.pipeline_context = _noop_ctx
        yue2_model.runtime_flags = _noop_flags
        try:
            res = yue2_model.generate(
                pipe, style="rock", lyrics="hi", cot="melody", seed=1,
                on_stage=lambda label, done, tot, unit: events.append((label, done, tot, unit)),
                on_vae_progress=lambda done, tot: vae_events.append((done, tot)),
            )
        finally:
            yue2_model.pipeline_context = orig_ctx
            yue2_model.runtime_flags = orig_flags

        self.assertEqual(res, "AUDIO")
        self.assertFalse(pipe.progress)  # restored after generate()
        labels = [e[0] for e in events]
        self.assertIn("Planning score", labels)
        self.assertIn("Generating song", labels)
        self.assertIn("Synthesizing audio", labels)
        self.assertIn("Decoding audio", labels)
        # Synthesizing audio emitted 0, 1/4, 2/4, 3/4, 4/4
        synth = [(d, t) for l, d, t, _u in events if l == "Synthesizing audio"]
        self.assertEqual(synth, [(0, None), (1, 4), (2, 4), (3, 4), (4, 4)])
        self.assertEqual(vae_events[-1], (4, 4))


if __name__ == "__main__":
    unittest.main()
