"""Explicit MiVOLO preview service sharing bounded decoding and serialized inference."""
from threading import Lock
from age_intelligence.backend.service import InferenceService
from age_intelligence.inference.mivolo_predictor import MivoloPredictor


class MivoloInferenceService(InferenceService):
    def __init__(self,settings):
        if settings.threads!=4:raise ValueError('Validated MiVOLO preview requires four CPU threads')
        self.settings=settings
        self.predictor=MivoloPredictor()
        self._lock=Lock()

    def model_info(self):
        return dict(self.predictor.model_info(),max_upload_bytes=self.settings.max_upload_bytes,
                    max_image_pixels=self.settings.max_image_pixels)
