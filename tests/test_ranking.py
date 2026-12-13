import math
import unittest

import numpy as np
import pandas as pd

from ranking.common import KEY, paths, validate_scores
from ranking.run import ndcg
from ranking.verify import align, compare, reference


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            ("a", "2", 3, 1.), ("a", "10", 1, 1.),
            ("b", "1", 0, 2.), ("c", "1", 3, 2.),
        ], columns=KEY + ["target", "score"])

    def test_linear_gain_lexical_ties_and_empty_groups(self):
        expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
        for f in [self.frame, self.frame.iloc[::-1]]:
            for result in (ndcg(f), reference(f, f.score)):
                self.assertEqual(set(result.index), {"a", "c"})
                self.assertAlmostEqual(result["a"], expected)
                self.assertEqual(result["c"], 1)

    def test_cutoff(self):
        f = pd.DataFrame(dict(search_id="q", item_id=list("abcdefghijk"),
                              target=[0]*10 + [1], score=range(11, 0, -1)))
        self.assertEqual(ndcg(f).iloc[0], 0)
        self.assertEqual(reference(f, f.score).iloc[0], 0)

    def test_no_actions(self):
        f = self.frame.query("target == 0")
        with self.assertRaises(ValueError):
            ndcg(f)
        with self.assertRaises(ValueError):
            reference(f, f.score)

    def test_validate(self):
        for scores in [[np.nan], [np.inf], [], [[1]], ["1"]]:
            with self.assertRaises(ValueError):
                validate_scores(scores, 1)
        with self.assertRaises(ValueError):
            paths("E00", "../outside")

    def test_keys(self):
        truth = self.frame.drop(columns="score")
        pred = self.frame.drop(columns="target")
        np.testing.assert_array_equal(align(truth, pred.iloc[::-1]), self.frame.score)
        for bad in [pred.iloc[1:], pred.iloc[[1, 1, 2, 3]], pred.assign(item_id="unknown"),
                    pred.assign(target=1), pred.assign(score=np.inf)]:
            with self.assertRaises(ValueError):
                align(truth, bad)

    def test_paired_differences(self):
        scores = pd.Series([.75, .5], index=["a", "c"])
        result = compare(scores, scores.iloc[::-1] - .25, ["a"])
        self.assertEqual(result["ci95"], [.25, .25])
        self.assertEqual(result["slices"]["contact"]["groups"], 1)
