from __future__ import annotations

import contextlib
import io
import unittest
from unittest.mock import patch

from src.data_loader import WDIDataError, load_tri_data


class DataLoaderTests(unittest.TestCase):
    @patch("src.data_loader.fetch_wdi_data", side_effect=TimeoutError("network timeout"))
    def test_explicit_wdi_mode_fails_closed(self, _mock_fetch) -> None:
        with self.assertRaises(WDIDataError) as context:
            load_tri_data(source="wdi", save=False)

        self.assertIn("No sample-data fallback was used", str(context.exception))

    @patch("src.data_loader.fetch_wdi_data", side_effect=TimeoutError("network timeout"))
    def test_auto_mode_labels_sample_fallback(self, _mock_fetch) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            result = load_tri_data(source="auto", save=False)

        self.assertEqual(result.source_used, "sample_fallback_after_wdi_failure")
        self.assertTrue(result.raw_data["data_source_note"].str.contains("Synthetic").all())


if __name__ == "__main__":
    unittest.main()
