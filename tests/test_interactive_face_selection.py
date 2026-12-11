"""Synthetic routing/API tests; no model inference or final-test data."""
import io
import json
from pathlib import Path
import sys
from threading import Lock
import unittest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from age_intelligence.backend.public_mivolo_app import create_public_app
from age_intelligence.backend.public_mivolo_service import PublicMivoloInferenceService
from age_intelligence.backend.service import BackendSettings, decode_image, ImageRequestError
from age_intelligence.inference.public_mivolo import PublicMivoloPredictor
from age_intelligence.inference.face_detection import FaceDetection


def encoded(rgb):
    stream = io.BytesIO(); Image.fromarray(rgb).save(stream, format='PNG'); return stream.getvalue()


class Detector:
    def __init__(self): self.faces = [FaceDetection(2, 2, 8, 8, .95), FaceDetection(18, 2, 8, 8, .90)]
    def detect(self, rgb): return self.faces


class Adapter:
    def __init__(self): self.calls = []
    def predict(self, rgb): self.calls.append(rgb.copy()); return float(rgb.mean())


def service():
    obj = PublicMivoloInferenceService.__new__(PublicMivoloInferenceService)
    obj.settings, obj._lock = BackendSettings(), Lock()
    obj.predictor = PublicMivoloPredictor.__new__(PublicMivoloPredictor)
    obj.predictor.deployment = json.loads((ROOT / 'config/mivolo_public_deployment.json').read_text())
    obj.predictor.calibrators = {k: json.loads((ROOT / f'artifacts/mivolo_absolute_calibration_v1/calibrator_{k}.json').read_text()) for k in ('80', '90')}
    obj.predictor.detector, obj.predictor.adapter = Detector(), Adapter()
    return obj


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.service = service()
        self.rgb = np.zeros((30, 32, 3), dtype=np.uint8)
        self.rgb[2:10, 2:10] = 25; self.rgb[2:10, 18:26] = 60
        self.data = encoded(self.rgb)

    def test_select_first_second_and_back_actual_crop_routing(self):
        first = self.service.predict_bytes(self.data)
        self.assertEqual(first['age_years'], 25.)
        self.assertEqual(first['face_count'], 2)
        ids = [f['id'] for f in first['detected_faces']]
        for token, point, group, x in [(ids[0], 25., '20-39', 2), (ids[1], 60., '60+', 18), (ids[0], 25., '20-39', 2)]:
            value = self.service.predict_bytes(self.data, token)
            self.assertEqual(value['age_years'], point); self.assertEqual(value['age_group'], group)
            self.assertEqual(value['selected_face']['x'], x); self.assertEqual(value['selected_face_id'], token)
            self.assertEqual(value['selection_mode'], 'user_selected')
            self.assertEqual(set(value['scientific_intervals']), {'80', '90'})
        self.assertEqual(len(self.service.predictor.adapter.calls), 4)

    def test_stale_and_invalid_ids_fail_without_inference(self):
        result = self.service.predict_bytes(self.data); token = result['selected_face_id']
        changed = self.rgb.copy(); changed[0, 0] = 1
        calls = len(self.service.predictor.adapter.calls)
        for data, key in [(encoded(changed), token), (self.data, '0'*64)]:
            with self.assertRaises(ImageRequestError) as caught: self.service.predict_bytes(data, key)
            self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(len(self.service.predictor.adapter.calls), calls)

    def test_order_is_deterministic_with_geometry_tie_breaks(self):
        a = self.service.predict_bytes(self.data)
        self.service.predictor.detector.faces.reverse()
        b = self.service.predict_bytes(self.data)
        self.assertEqual(a['detected_faces'], b['detected_faces'])
        self.assertEqual(a['selected_face_id'], b['selected_face_id'])

    def test_single_and_no_face(self):
        self.service.predictor.detector.faces = self.service.predictor.detector.faces[:1]
        self.assertEqual(self.service.predict_bytes(self.data)['age_years'], 25.)
        self.service.predictor.detector.faces = []
        value = self.service.predict_bytes(self.data)
        self.assertEqual(value['status'], 'no_face_detected'); self.assertEqual(value['detected_faces'], [])
        self.assertIsNone(value['selected_face_id']); self.assertIsNone(value['age_years'])

    def test_exif_orientation_is_normalized_before_detection(self):
        stream = io.BytesIO(); exif = Image.Exif(); exif[274] = 6
        Image.new('RGB', (32, 24), 'white').save(stream, format='JPEG', exif=exif)
        decoded = decode_image(stream.getvalue(), self.service.settings)
        self.assertEqual(decoded.shape, (32, 24, 3))
        response = self.service.predict_bytes(stream.getvalue())
        self.assertEqual(response['image']['width'], 24); self.assertEqual(response['image']['height'], 32)

    def test_api_roundtrip_and_validation(self):
        with TestClient(create_public_app(service_factory=lambda _: self.service)) as client:
            first = client.post('/api/v1/predict', files={'image': ('x.png', self.data)}).json()
            token = first['detected_faces'][1]['id']
            result = client.post('/api/v1/select-face', data={'face_id': token}, files={'image': ('x.png', self.data)})
            self.assertEqual(result.status_code, 200); self.assertEqual(result.json()['age_years'], 60.)
            self.assertEqual(result.headers['cache-control'], 'no-store')
            self.assertEqual(client.post('/api/v1/select-face', data={'face_id': '0'*64}, files={'image': ('x.png', self.data)}).status_code, 409)
            self.assertEqual(client.post('/api/v1/select-face', data={'face_id': 'bad'}, files={'image': ('x.png', self.data)}).status_code, 400)
            self.assertEqual(client.post('/api/v1/select-face', files={'image': ('x.png', self.data)}).status_code, 400)
            self.assertEqual(client.post('/api/v1/select-face', data={'face_id': token, 'extra': 'x'}, files={'image': ('x.png', self.data)}).status_code, 400)


if __name__ == '__main__': unittest.main()
