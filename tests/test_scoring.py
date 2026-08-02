from __future__ import annotations

import unittest

import pandas as pd

from src.feature_engineering import RISK_FEATURES
from src.scoring import TRI_WEIGHTS, score_tri


class ScoringTests(unittest.TestCase):
    def test_top_driver_uses_weighted_contribution(self) -> None:
        row = {feature: 0.0 for feature in RISK_FEATURES}
        row.update(
            {
                "country": "Example",
                "region": "Test region",
                "year": 2025,
                "neet_risk": 0.60,
                "education_gap_risk": 1.00,
            }
        )

        scored = score_tri(pd.DataFrame([row])).iloc[0]

        self.assertEqual(scored["top_risk_driver"], "NEET risk")
        self.assertEqual(scored["second_risk_driver"], "Education gap")

    def test_score_reconciles_to_weighted_contributions(self) -> None:
        row = {feature: (index + 1) / 10 for index, feature in enumerate(RISK_FEATURES)}
        row.update({"country": "Example", "region": "Test region", "year": 2025})

        scored = score_tri(pd.DataFrame([row])).iloc[0]
        expected = sum(row[feature] * weight for feature, weight in TRI_WEIGHTS.items()) * 100
        contribution_total = sum(
            scored[f"{feature}_weighted_contribution"] for feature in RISK_FEATURES
        )

        self.assertAlmostEqual(scored["tri_score"], expected, places=2)
        self.assertAlmostEqual(contribution_total * 100, expected, places=4)


if __name__ == "__main__":
    unittest.main()
