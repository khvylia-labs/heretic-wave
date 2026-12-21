import unittest
from heretic.engineering_compute import summarize


class ComputeTests(unittest.TestCase):
    def test_summary(self):
        result = summarize([-1, 1, -1, 1])
        self.assertEqual(result["mean"], 0)
        self.assertEqual(result["rms"], 1)
        self.assertEqual(result["population_stddev"], 1)

    def test_invalid(self):
        for values in ([], [float("nan")], [float("inf")], [1e101], [0]*4097):
            with self.subTest(length=len(values)):
                with self.assertRaises(ValueError):
                    summarize(values)
