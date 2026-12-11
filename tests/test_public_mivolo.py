"""Public runtime regressions; no dataset or final-evaluation access."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from age_intelligence.inference import public_mivolo as public
from age_intelligence.inference.mivolo_predictor import MivoloPredictor, RADII
from age_intelligence.inference.face_detection import FaceDetection
from age_intelligence.inference.age_predictor import AgePredictor, AgePredictorConfig


class Adapter:
    def __init__(self, age): self.age = age
    def predict(self, crop): return self.age


class Detector:
    score_threshold = .6
    nms_threshold = .3
    top_k = 5000
    MAX_DETECTION_SIDE = 1280
    def __init__(self, count=1): self.count = count
    def detect(self, rgb): return [FaceDetection(2., 2., 10., 10., .9)] * self.count


class PublicBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        for relative in public.ARTIFACT_FILES + public.SOURCE_FILES + ('config/mivolo_public_deployment.json',):
            target = cls.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_public_binding_with_real_coral_present(self):
        if not (ROOT / 'artifacts/seed_comparison/coral_seed_43/best_model.keras').is_file():
            self.skipTest('Optional CORAL checkpoint is excluded from the Demo distribution')
        self.assertTrue((ROOT / 'artifacts/seed_comparison/coral_seed_43/best_model.keras').is_file())
        self.assertEqual(public.load_public_binding()[0]['contract_id'], 'mivolo-public-runtime-v1')

    def test_isolated_startup_without_coral_or_historical_deployment(self):
        self.assertFalse((self.root / 'artifacts/seed_comparison').exists())
        self.assertFalse((self.root / 'config/mivolo_deployment.json').exists())
        with patch.object(public, 'ROOT', self.root):
            predictor = public.PublicMivoloPredictor(adapter=Adapter(25.), detector=Detector())
        self.assertEqual(predictor.predict_rgb(np.zeros((24, 24, 3), dtype=np.uint8))['age_years'], 25.)

    def test_every_required_artifact_missing_is_rejected(self):
        for relative in public.ARTIFACT_FILES:
            with self.subTest(path=relative):
                path = self.root / relative
                hidden = path.with_name(path.name + '.test-hidden')
                path.rename(hidden)
                try:
                    with self.assertRaisesRegex(ValueError, 'required artifact/source hash mismatch'):
                        public.load_public_binding(self.root)
                finally: hidden.rename(path)

    def test_modified_weight_detector_calibrator_and_source_are_rejected(self):
        for relative in (public.ARTIFACT_FILES[0], public.ARTIFACT_FILES[1], public.CALIBRATION + 'calibrator_80.json',
                         'scripts/mivolo_validation_support.py'):
            with self.subTest(path=relative):
                path = self.root / relative
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b'\nmodified')
                    with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                        public.load_public_binding(self.root)
                finally: path.write_bytes(original)

    def test_manifest_cannot_drop_required_pin_or_change_packages(self):
        path = self.root / 'config/mivolo_public_deployment.json'
        original = path.read_bytes()
        for mode in ('drop', 'packages'):
            try:
                value = json.loads(original)
                if mode == 'drop': value['artifact_hashes'].pop(public.ARTIFACT_FILES[0])
                else: value['packages']['numpy'] = '0.invalid'
                path.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, 'runtime contract differs'):
                    public.load_public_binding(self.root)
            finally: path.write_bytes(original)

    def test_unexpected_manifest_member_is_rejected(self):
        path = self.root / 'config/mivolo_public_deployment.json'
        original = path.read_bytes()
        value = json.loads(original)
        # Pin-set completeness is checked before accepting any file substitution.
        value['artifact_hashes']['unexpected/file'] = '0' * 64
        try:
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError): public.load_public_binding(self.root)
        finally: path.write_bytes(original)

    def test_fixed_detector_pin_cannot_be_replaced_with_modified_file(self):
        manifest = self.root / 'config/mivolo_public_deployment.json'
        original_manifest = manifest.read_bytes()
        detector = self.root / public.ARTIFACT_FILES[1]
        original_detector = detector.read_bytes()
        try:
            detector.write_bytes(b'not the approved detector')
            value = json.loads(original_manifest)
            value['artifact_hashes'][public.ARTIFACT_FILES[1]] = public.sha(detector)
            manifest.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'Unapproved public model/calibrator pins'):
                public.load_public_binding(self.root)
        finally:
            detector.write_bytes(original_detector)
            manifest.write_bytes(original_manifest)

    def test_package_version_mismatch_is_rejected(self):
        with patch.object(public.importlib.metadata, 'version', return_value='invalid'):
            with self.assertRaisesRegex(ValueError, 'version differs'):
                public.load_public_binding(self.root)

    def test_coral_missing_checkpoint_still_fails(self):
        threading = SimpleNamespace(set_intra_op_parallelism_threads=lambda n: None,
                                    set_inter_op_parallelism_threads=lambda n: None)
        fake_tf = SimpleNamespace(config=SimpleNamespace(threading=threading))
        with patch.dict(sys.modules, {'tensorflow': fake_tf}):
            with self.assertRaisesRegex(FileNotFoundError, 'Age model not found'):
                AgePredictor(AgePredictorConfig(
                    model_path=self.root / 'missing_coral.keras',
                    detector_model_path=self.root / public.ARTIFACT_FILES[1]))

    def test_historical_source_and_contract_hashes_unchanged(self):
        historic = json.loads((ROOT / 'config/mivolo_deployment.json').read_text())
        missing = [p for p in historic['artifact_hashes'] if not (ROOT / p).is_file()]
        if missing:
            self.skipTest('Historical research inventory excluded from Demo: ' + ', '.join(missing))
        for relative, expected in historic['artifact_hashes'].items():
            with self.subTest(path=relative): self.assertEqual(public.sha(ROOT / relative), expected)

    def test_identical_prediction_methods_and_output_contracts(self):
        self.assertIs(public.PublicMivoloPredictor.predict_rgb, MivoloPredictor.predict_rgb)
        self.assertIs(public.PublicMivoloPredictor.model_info, MivoloPredictor.model_info)
        deployment, calibrators = public.load_public_binding()
        for count in (0, 1, 2):
            for age in (2., 12.999, 13., 19.999, 20., 39.999, 40., 59.999, 60., 120., -50.):
                old = MivoloPredictor.__new__(MivoloPredictor)
                old.deployment, old.calibrators = deployment, calibrators
                old.adapter, old.detector = Adapter(age), Detector(count)
                new = public.PublicMivoloPredictor(adapter=Adapter(age), detector=Detector(count))
                rgb = np.zeros((24, 24, 3), dtype=np.uint8)
                self.assertEqual(new.predict_rgb(rgb), old.predict_rgb(rgb))
                self.assertEqual(new.model_info(), old.model_info())


if __name__ == '__main__': unittest.main()
