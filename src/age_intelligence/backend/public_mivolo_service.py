"""Public Demo service using the independent MiVOLO runtime contract."""
from threading import Lock
import copy
import hashlib
import json
from age_intelligence.backend.mivolo_service import MivoloInferenceService
from age_intelligence.backend.service import decode_image, ImageRequestError
from age_intelligence.inference.public_mivolo import PublicMivoloPredictor


class PublicMivoloInferenceService(MivoloInferenceService):
    def __init__(self, settings):
        if settings.threads != 4:
            raise ValueError('Validated MiVOLO requires four CPU threads')
        self.settings = settings
        self.predictor = PublicMivoloPredictor()
        self._lock = Lock()

    def predict_bytes(self, data, face_id=None):
        # Detection and inference share the original bounded request lock.
        with self._lock:
            rgb = decode_image(data, self.settings)
            faces = self.predictor.detector.detect(rgb)
            # Stable geometric tie-breaks; identifiers are bound to normalized
            # pixels, dimensions, detector and exact box, not a client index.
            faces = sorted(faces, key=lambda f: (-f.area, f.x, f.y, f.width, f.height, f.score))
            image_hash = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
            catalog = []
            for index, face in enumerate(faces):
                box = dict(x=face.x, y=face.y, width=face.width, height=face.height,
                           detector_score=face.score)
                identity = [image_hash, self.predictor.model_info()['detector_model_sha256'], index, box]
                token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                catalog.append(dict(id=token, box=box))
            selected = 0
            if face_id is not None:
                matches = [i for i, face in enumerate(catalog) if face['id'] == face_id]
                if len(matches) != 1:
                    raise ImageRequestError(409, 'Face selection is invalid or belongs to another image. Analyze the photo again.')
                selected = matches[0]
            ordered = ([faces[selected]] + faces[:selected] + faces[selected+1:]) if faces else []
            class SelectedDetector:
                def detect(self, image): return ordered
            # Reuse the frozen prediction, crop, scalar, age-group and interval
            # methods; do not mutate the shared predictor's detector.
            predictor = copy.copy(self.predictor)
            predictor.detector = SelectedDetector()
            result = predictor.predict_rgb(rgb)
            result.update(image=dict(width=rgb.shape[1], height=rgb.shape[0], coordinates='exif_oriented_pixels'),
                          detected_faces=catalog, selected_face_id=catalog[selected]['id'] if catalog else None,
                          selection_mode='user_selected' if face_id is not None else 'largest_face_default')
            return result
