import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from marvinos_video import pipeline, speed
from marvinos_video.models import DEFAULT_MODEL, MODELS


class SpeedTests(unittest.TestCase):
    def test_shipped_calibration_matches_default_model(self):
        data = speed.load_calibration(DEFAULT_MODEL)
        self.assertIsNotNone(data)
        self.assertEqual(len(data["mag_ratios"]), MODELS[DEFAULT_MODEL]["steps"])
        self.assertEqual(speed.resolve_speed(DEFAULT_MODEL, None).id, "balanced")

    def test_schedule_keeps_early_steps_and_limits_runs(self):
        ratios = [0.999] * 50
        for name, limit in (("balanced", 2), ("fast", 4)):
            schedule = speed.skip_schedule(ratios, speed.PRESETS[name])
            self.assertFalse(any(schedule[:10]))
            run = 0
            for skipped in schedule:
                run = run + 1 if skipped else 0
                self.assertLessEqual(run, limit)
        self.assertFalse(any(speed.skip_schedule(ratios, speed.PRESETS["full"])))

    def test_schedule_stops_at_threshold(self):
        # 0.97 per step: error 0.03, then 0.03 + 0.0591 exceeds 0.06.
        preset = speed.SpeedPreset("test", "Test", "", max_skip_steps=4, threshold=0.06)
        schedule = speed.skip_schedule([0.97] * 50, preset)
        self.assertEqual(schedule[10:14], [True, False, True, False])

    def test_fast_skips_more_than_balanced(self):
        ratios = speed.load_calibration(DEFAULT_MODEL)["mag_ratios"]
        balanced = sum(speed.skip_schedule(ratios, speed.PRESETS["balanced"]))
        fast = sum(speed.skip_schedule(ratios, speed.PRESETS["fast"]))
        self.assertGreater(balanced, 0)
        self.assertGreater(fast, balanced)

    def test_unknown_speed_is_refused_before_the_gpu_lease(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            pipeline, "model_weights_ready", return_value=(True, "")
        ), mock.patch.object(pipeline, "GpuLease") as lease:
            with self.assertRaises(speed.SpeedError):
                pipeline.run_generation(
                    mock.Mock(),
                    model_id=DEFAULT_MODEL,
                    prompt="a mug",
                    width=832,
                    height=480,
                    frames=81,
                    fps=16,
                    seed=0,
                    output_dir=Path(tmp),
                    speed="warp",
                )
            lease.assert_not_called()

    def test_missing_or_stale_calibration_falls_back_to_full(self):
        data = speed.load_calibration(DEFAULT_MODEL)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(speed, "CALIBRATION_DIR", Path(tmp)):
            self.assertEqual(speed.resolve_speed(DEFAULT_MODEL, None).id, "full")
            self.assertEqual([p.id for p in speed.available_presets(DEFAULT_MODEL)], ["full"])
            with self.assertRaises(speed.SpeedError):
                speed.resolve_speed(DEFAULT_MODEL, "fast")
            target = Path(tmp) / f"{DEFAULT_MODEL}.json"
            for broken in ({**data, "steps": 20}, {**data, "repo": "other"}, {**data, "mag_ratios": [0.0] * 50}):
                target.write_text(json.dumps(broken))
                self.assertIsNone(speed.load_calibration(DEFAULT_MODEL))


if __name__ == "__main__":
    unittest.main()
