"""Exercise running public Demo servers with bundled UI artwork, never datasets.

Run after starting backend and frontend. Generated fixtures/results stay ignored.
This verifies execution and API contracts, not age accuracy on real people.
"""
from io import BytesIO
import json
from pathlib import Path
import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/local_verification'
BACKEND = 'http://127.0.0.1:8000'
FRONTEND = 'http://127.0.0.1:3000'


def predict(url, image, face_id=None):
    data = {'face_id': face_id} if face_id is not None else {}
    return requests.post(url, files={'image': ('demo.png', image, 'image/png')},
                         data=data, timeout=90)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert requests.get(BACKEND + '/health', timeout=10).json() == {
        'status': 'ready', 'calibration_loaded': True}
    info = requests.get(BACKEND + '/api/v1/model-info', timeout=10).json()
    assert info['model_sha256'] == '96efb47051c038ebeec74b73b4253c5fd000433e5afcab7deee0bd8f3fa7bf18'
    portrait = Image.open(ROOT / 'frontend/public/portrait.webp').convert('RGB')
    silver = Image.open(ROOT / 'frontend/public/gallery-silver.webp').convert('RGB')
    single = ImageOps.contain(portrait, (640, 640))
    single.save(OUT / 'single.png')
    low = ImageOps.contain(portrait, (240, 240))
    low.save(OUT / 'low-resolution.png')
    group = Image.new('RGB', (1100, 600), (240, 240, 240))
    for image, x in [(portrait, 0), (silver, 560)]:
        group.paste(ImageOps.contain(image, (530, 580)), (x, 10))
    group.save(OUT / 'multi.png')
    report = {'fixture_source': 'Bundled AI UI artwork; no research datasets opened',
              'model_info': info, 'predictions': {}}
    for name in ['single', 'multi', 'low-resolution']:
        payload = (OUT / f'{name}.png').read_bytes()
        direct = predict(BACKEND + '/api/v1/predict', payload)
        direct.raise_for_status()
        result = direct.json()
        assert result['status'] == 'prediction_ready', result
        assert result['calibration_applied'] and set(result['scientific_intervals']) == {'80', '90'}
        assert result['age_group'] is not None
        proxied = predict(FRONTEND + '/api/predict', payload)
        proxied.raise_for_status()
        assert proxied.json() == result, 'Frontend proxy must preserve the real backend response'
        report['predictions'][name] = result
    assert report['predictions']['single']['face_count'] == 1
    multi = report['predictions']['multi']
    assert multi['face_count'] >= 2, multi
    payload = (OUT / 'multi.png').read_bytes()
    alternate = next(f['id'] for f in multi['detected_faces'] if f['id'] != multi['selected_face_id'])
    selected = predict(FRONTEND + '/api/select-face', payload, alternate)
    selected.raise_for_status()
    selected = selected.json()
    assert selected['selected_face_id'] == alternate and selected['selection_mode'] == 'user_selected'
    assert selected['selected_face'] != multi['selected_face']
    report['selected_face'] = selected
    assert predict(BACKEND + '/api/v1/select-face', payload, '0' * 64).status_code == 409
    assert predict(BACKEND + '/api/v1/predict', b'not an image').status_code == 400
    assert requests.post(BACKEND + '/api/v1/predict', json={}, timeout=10).status_code == 400
    empty = BytesIO()
    Image.new('RGB', (240, 240)).save(empty, format='PNG')
    no_face = predict(BACKEND + '/api/v1/predict', empty.getvalue())
    no_face.raise_for_status()
    assert no_face.json()['status'] == 'no_face_detected' and no_face.json()['age_years'] is None
    report['invalid_requests_and_no_face'] = 'PASS'
    report['proxy_parity_and_selection'] = 'PASS'
    (OUT / 'api-results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({name: {'age': r['age_years'], 'faces': r['face_count']}
                      for name, r in report['predictions'].items()}, indent=2))
    print('Real inference, intervals, proxy parity, alternate selection and error handling: PASS')


if __name__ == '__main__':
    main()
