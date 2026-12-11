"""Output/provenance guards only; no project data, ML imports or inference."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reproduce_natural_robustness as reproduction


class ReproductionGuardTests(unittest.TestCase):
    def fixtures(self, source):
        (source / "frozen_annotations.json").write_text("{}", encoding="utf-8")
        (source / "joined_records.json").write_text("[]", encoding="utf-8")
        lock = dict(study="extended_exploratory_development_audit", minimum_successes_each_group=15,
                    labels_sha256=hashlib.sha256(b"{}").hexdigest())
        (source / "analysis_input_lock.json").write_text(json.dumps(lock), encoding="utf-8")
        result = dict(joined_images=120, new_age_predictions=0,
                      input_lock_sha256=hashlib.sha256((source / "analysis_input_lock.json").read_bytes()).hexdigest())
        (source / "results.json").write_text(json.dumps(result), encoding="utf-8")
        return {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                for name in reproduction.APPROVED_DATA_HASHES}

    def test_existing_or_outside_destination_is_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            safe = Path(directory) / "safe"
            safe.mkdir()
            existing = safe / "old"
            existing.mkdir()
            with patch.object(reproduction, "SAFE_OUTPUT_ROOT", safe):
                for target in [safe, Path(directory) / "outside"]:
                    with self.assertRaises(ValueError):
                        reproduction.output_path(str(target))
                with self.assertRaises(FileExistsError):
                    reproduction.output_path(str(existing))
                new = safe / "new"
                self.assertEqual(reproduction.output_path(str(new)), new)
                self.assertFalse(new.exists())

    def test_final_or_other_inputs_cannot_enter_presentation(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                reproduction.saved_inputs(directory)

    def test_saved_scope_and_hash_binding_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            hashes = self.fixtures(source)
            with patch.object(reproduction, "SAVED", source), patch.object(reproduction, "APPROVED_DATA_HASHES", hashes):
                self.assertEqual(reproduction.saved_inputs(str(source))[0], source)
                (source / "frozen_annotations.json").write_text('{"changed":true}', encoding="utf-8")
                with self.assertRaises(ValueError):
                    reproduction.saved_inputs(str(source))

    def test_present_copies_inputs_and_preserves_original_plot_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "saved"
            source.mkdir()
            hashes = self.fixtures(source)
            (source / "figure_manifest.json").write_text("original manifest", encoding="utf-8")
            plot = SimpleNamespace(OUT=source, DEST=root / "approved-figures")
            report = SimpleNamespace(ROOT=root, a=SimpleNamespace(OUT=source))
            def figures():
                plot.DEST.mkdir(parents=True)
                (plot.OUT / "figure_manifest.json").write_text("new manifest", encoding="utf-8")
            plot.main = figures
            report.main = lambda: (report.ROOT / "reports/toy.md").write_text("synthetic report", encoding="utf-8")
            destination = root / "safe/new"
            with patch.object(reproduction, "SAVED", source), patch.object(reproduction, "APPROVED_DATA_HASHES", hashes), patch.object(reproduction, "SAFE_OUTPUT_ROOT", root / "safe"), patch.object(reproduction.importlib, "import_module", side_effect=[plot, report]):
                reproduction.main(["--stage", "present", "--output-dir", str(destination)])
            self.assertEqual((source / "figure_manifest.json").read_text(), "original manifest")
            self.assertEqual((destination / "inputs/figure_manifest.json").read_text(), "new manifest")
            self.assertEqual(plot.OUT, source)
            self.assertEqual(report.a.OUT, source)
            self.assertFalse((root / "approved-figures").exists())

    def test_analysis_is_redirected_and_must_match_approved_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "saved"
            source.mkdir()
            hashes = self.fixtures(source)
            module = SimpleNamespace(OUT=source)
            def analyze():
                module.OUT.mkdir()
                self.fixtures(module.OUT)
            module.main = analyze
            destination = root / "safe/new"
            with patch.object(reproduction, "SAVED", source), patch.object(reproduction, "APPROVED_DATA_HASHES", hashes), patch.object(reproduction, "SAFE_OUTPUT_ROOT", root / "safe"), patch.object(reproduction.importlib, "import_module", return_value=module):
                reproduction.main(["--stage", "analyze", "--output-dir", str(destination)])
            self.assertEqual(module.OUT, source)
            self.assertEqual((source / "results.json").read_bytes(), (destination / "results.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
