import unittest
from unittest.mock import patch

import pandas as pd

from experiments import E01
from ranking.common import validate_scores


class RegressionTest(unittest.TestCase):
    def test_unseen_and_missing_categories(self):
        train = pd.DataFrame({
            "pctr": [.01, .1, .2, .5, .8, .9],
            "price": [50, 100, 25, 30, 60, 200],
            "item_age_days": [1, 2, 1, 3, 5, 6],
            "category": [10, 10, 2, 2, 3, 3],
            "location_id": [1, 2, 3, 1, 2, 3],
        })
        valid = train.iloc[:2].copy()
        valid["category"] = [999, None]
        with patch.dict(E01.PARAMS, iterations=2, verbose=False):
            scores = E01.predict(train, pd.Series([0, 0, 1, 0, 1, 3]), valid)
        validate_scores(scores, len(valid))
