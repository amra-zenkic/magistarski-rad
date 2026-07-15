import unittest

from statistics_utils import wilson_interval


class WilsonIntervalTests(unittest.TestCase):
    def test_balanced_proportion(self) -> None:
        lower, upper = wilson_interval(50, 100)
        self.assertAlmostEqual(lower, 0.403832, places=6)
        self.assertAlmostEqual(upper, 0.596168, places=6)

    def test_zero_successes_has_nonzero_upper_bound(self) -> None:
        lower, upper = wilson_interval(0, 10)
        self.assertEqual(lower, 0.0)
        self.assertAlmostEqual(upper, 0.277533, places=6)

    def test_all_successes_has_nonzero_lower_bound(self) -> None:
        lower, upper = wilson_interval(10, 10)
        self.assertAlmostEqual(lower, 0.722467, places=6)
        self.assertEqual(upper, 1.0)

    def test_rejects_invalid_counts(self) -> None:
        for successes, trials in ((0, 0), (-1, 10), (11, 10)):
            with self.subTest(successes=successes, trials=trials):
                with self.assertRaises(ValueError):
                    wilson_interval(successes, trials)


if __name__ == "__main__":
    unittest.main()
