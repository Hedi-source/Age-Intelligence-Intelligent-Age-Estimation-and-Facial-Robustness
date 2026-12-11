"""Actual HTTP/native parity on two fixed training fixtures and generated invalid/blank inputs only."""
from io import BytesIO
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from age_intelligence.backend.app import create_app
from age_intelligence.backend.service import BackendSettings
from age_intelligence.backend.mivolo_service import MivoloInferenceService
from age_intelligence.inference.mivolo_predictor import sha,RADII
from age_intelligence.inference.face_detection import crop_face_square


def main():
    from fastapi.testclient import TestClient
    fixture=json.loads((ROOT/'artifacts/mivolo_pilot/fixture_manifest.json').read_text())
    pilot=json.loads((ROOT/'artifacts/mivolo_pilot/v2_result.json').read_text())
    started=time.perf_counter();comparisons=[]
    with TestClient(create_app(BackendSettings(),MivoloInferenceService)) as client:
        assert client.get('/health').json()['status']=='ready'
        info=client.get('/api/v1/model-info').json()
        assert info['target_coverages']==[.8,.9] and not info['personal_confidence_available']
        predictor=client.app.state.service.predictor
        for index,row in enumerate(fixture['rows'][:2]):
            path=(ROOT/'datasets/UTKFace')/row['filename'];assert sha(path)==row['sha256']
            with Image.open(path) as img:rgb=np.asarray(ImageOps.exif_transpose(img).convert('RGB'),dtype=np.uint8)
            face=predictor.detector.detect(rgb)[0]
            direct=predictor.adapter.predict(crop_face_square(rgb,face,0.))
            response=client.post('/api/v1/predict',files={'image':('training.jpg',path.read_bytes(),'image/jpeg')})
            assert response.status_code==200,response.text
            data=response.json();assert abs(data['age_years']-direct)<1e-4
            assert abs(direct-pilot['predictions'][index]['age'])<1e-4
            for level,q in RADII.items():
                np.testing.assert_allclose(data['scientific_intervals'][level]['bounds_years'],[max(0,direct-q),min(120,direct+q)],rtol=0,atol=1e-9)
            assert 'confidence' not in data and 'risk_score' not in data
            comparisons.append(dict(native_age=direct,http_age=data['age_years'],group=data['age_group'],intervals=data['scientific_intervals']))
        stream=BytesIO();Image.new('RGB',(128,128),'gray').save(stream,format='PNG')
        blank=client.post('/api/v1/predict',files={'image':('blank.png',stream.getvalue(),'image/png')}).json()
        assert blank['status']=='no_face_detected' and blank['age_years'] is None and blank['scientific_intervals'] is None
        assert client.post('/api/v1/predict',files={'image':('bad.jpg',b'invalid')}).status_code==400
    result=dict(training_fixture_parity=comparisons,blank_and_invalid_checks_passed=True,
        final_test_or_calibration_images_opened=False,temporary_service_stopped=True,
        elapsed_seconds=time.perf_counter()-started)
    out=ROOT/'artifacts/mivolo_integration_smoke';out.mkdir(parents=True,exist_ok=True)
    (out/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
