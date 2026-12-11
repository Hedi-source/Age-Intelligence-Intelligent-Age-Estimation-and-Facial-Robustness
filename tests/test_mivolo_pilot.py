"""Pilot isolation and artifact checks; no model imports or dataset reads."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_mivolo_pilot as downloads
import run_mivolo_pilot as pilot


class PilotTests(unittest.TestCase):
    def test_v1_candidates_are_all_explicit_face_only_links(self):
        self.assertEqual(len(downloads.CANDIDATES), 4)
        self.assertIn("v1_imdb_age", downloads.CANDIDATES)
        self.assertIn("v1_utk_age_gender", downloads.CANDIDATES)

    def test_html_download_is_never_promoted_to_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.bin"
            path.write_bytes(b"original")
            def response(command, **kwargs):
                Path(command[-2]).write_bytes(b"<!DOCTYPE html><html>Quota exceeded</html>")
            with patch.object(downloads.subprocess, "run", side_effect=response):
                with self.assertRaises(ValueError):
                    downloads.download("https://example.invalid/file", path)
            self.assertEqual(path.read_bytes(), b"original")
            self.assertFalse(path.with_suffix(".bin.partial").exists())

    def test_changed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            (base / "upstream").mkdir()
            (base / "upstream/LICENSE").write_text("changed")
            (base / "downloads.json").write_text(json.dumps({"artifacts": {
                "source/LICENSE": {"status": "downloaded", "sha256": "wrong"}}}))
            with patch.object(pilot, "BASE", base):
                with self.assertRaisesRegex(ValueError, "changed"):
                    pilot.verify_downloads()


if __name__ == "__main__":
    unittest.main()
