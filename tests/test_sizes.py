import unittest

from marvinos_video.sizes import SizeError, VideoSpec, validate_generation


class SizeTests(unittest.TestCase):
    def test_default_clip(self) -> None:
        spec = validate_generation(832, 480, 81, 16)
        self.assertEqual(spec, VideoSpec(832, 480, 81, 16))

    def test_rejects_odd_multiple(self) -> None:
        with self.assertRaises(SizeError):
            validate_generation(830, 480, 81, 16)

    def test_rejects_bad_frame_count(self) -> None:
        with self.assertRaises(SizeError):
            validate_generation(832, 480, 80, 16)

    def test_rejects_too_many_frames(self) -> None:
        with self.assertRaises(SizeError):
            validate_generation(832, 480, 85, 16)


if __name__ == "__main__":
    unittest.main()
