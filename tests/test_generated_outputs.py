from __future__ import annotations

import unittest
import zipfile
from pathlib import Path

import pandas as pd

from src.feature_engineering import RISK_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class GeneratedOutputTests(unittest.TestCase):
    def test_ranked_drivers_match_largest_weighted_contributions(self) -> None:
        rankings = pd.read_csv(PROJECT_ROOT / "outputs" / "tri_rankings.csv")
        contribution_columns = [
            f"{feature}_weighted_contribution" for feature in RISK_FEATURES
        ]
        expected_columns = [column.replace("_weighted_contribution", "") for column in contribution_columns]
        labels = {
            "neet_risk": "NEET risk",
            "youth_unemployment_risk": "Youth unemployment risk",
            "poverty_risk": "Poverty exposure",
            "education_gap_risk": "Education gap",
            "labor_market_risk": "Labor-market weakness",
            "inflation_risk": "Inflation pressure",
            "dependency_risk": "Dependency pressure",
            "income_weakness_risk": "Income weakness",
        }

        for _, row in rankings.iterrows():
            largest = row[contribution_columns].astype(float).idxmax()
            feature = largest.replace("_weighted_contribution", "")
            self.assertIn(feature, expected_columns)
            self.assertEqual(row["top_risk_driver"], labels[feature])

    def test_workbook_contains_formulas_and_charts(self) -> None:
        workbook_path = PROJECT_ROOT / "outputs" / "TRI_dashboard.xlsx"
        with zipfile.ZipFile(workbook_path) as archive:
            worksheet_xml = "".join(
                archive.read(name).decode("utf-8")
                for name in archive.namelist()
                if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
            )
            chart_files = [
                name
                for name in archive.namelist()
                if name.startswith("xl/charts/chart") and name.endswith(".xml")
            ]

        self.assertGreater(worksheet_xml.count("<f>"), 500)
        self.assertGreaterEqual(len(chart_files), 3)


if __name__ == "__main__":
    unittest.main()
