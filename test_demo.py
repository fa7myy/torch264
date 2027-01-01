"""Offline checks for the public demo cache."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import demo


class DemoTests(unittest.TestCase):
    def test_bad_archive_is_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(demo, "urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaisesRegex(ValueError, "Unexpected UCI"):
                    demo.prepare(folder)
            self.assertEqual(list(folder.iterdir()), [])

    def test_cached_run_needs_no_download_or_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = folder / "digits.zip", folder / "mobile.pt"
            for path in files:
                path.touch()
            with patch.object(demo, "urlopen") as download, patch.object(
                demo.digits, "train"
            ) as train:
                self.assertEqual(demo.prepare(folder), files)
                download.assert_not_called()
                train.assert_not_called()
