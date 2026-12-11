"""Generate preview binding from approved artifacts, never dataset manifests/images."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from age_intelligence.inference.mivolo_predictor import sha,load_binding


def main():
    directory=ROOT/'artifacts/mivolo_absolute_calibration_v1'
    lock=json.loads((directory/'protocol_lock.json').read_text())
    sources=list(lock['source_hashes'])+['src/age_intelligence/inference/mivolo_predictor.py',
        'src/age_intelligence/backend/mivolo_service.py','scripts/serve_mivolo_backend.py',
        'artifacts/mivolo_pilot/weights/v2/model.safetensors','artifacts/models/face_detection_yunet_2023mar.onnx',
        'artifacts/mivolo_absolute_calibration_v1/protocol_lock.json',
        'artifacts/mivolo_absolute_calibration_v1/calibrator_80.json','artifacts/mivolo_absolute_calibration_v1/calibrator_90.json']
    # Existing calibrated sources must not be re-bound to changed implementations.
    if any(sha(ROOT/p)!=pin for p,pin in lock['source_hashes'].items()):raise ValueError('Calibrated source changed')
    value=dict(schema_version=1,preview_only=True,pipeline=lock['pipeline'],packages=lock['packages'],
        artifact_hashes={p:sha(ROOT/p) for p in sources},independent_final_test_evaluated=False,
        weight_license='CC-BY-NC-4.0',upstream_code_license='Apache-2.0')
    path=ROOT/'config/mivolo_deployment.json'
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Existing deployment differs; review before changing binding')
    with path.open('w',encoding='utf-8',newline='\n') as file:file.write(json.dumps(value,indent=2)+'\n')
    load_binding(path)
    print('Preview artifact/source/calibrator binding verified. No dataset was opened.')


if __name__=='__main__':main()
