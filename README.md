# AgeLens — AI Facial Age Estimation

**iWISE London 2026 · Age Intelligence (Challenge 7)**

AgeLens is a web application that estimates an **approximate age** from a face in a photo or webcam frame. It detects faces, lets the user choose a face in a group photo, and displays an age estimate, an age group, and calibrated age ranges. It is an educational/research prototype, **not an identity or legal-age verification tool**.

## What the project does

1. The user uploads a photo or captures a webcam frame in the **Next.js frontend**.
2. The photo is sent through the frontend API proxy to the **Python FastAPI backend**.
3. **YuNet** detects faces; the largest face is used by default. In uploaded photos, clicking a different detected face requests a new prediction for that face.
4. The selected face is cropped and preprocessed for the externally pretrained **MiVOLO v2** age model.
5. The backend returns an approximate age, a five-category age group, detected face information, and fixed calibrated **80% and 90% prediction intervals**. The frontend shows the result and allows downloading it.

The preview preserves the original uploaded image instead of recompressing it; a notice explains when a low-resolution image is enlarged. No-face cases and invalid face selections have explicit error handling. The system does **not** recognize a person's identity.

## Technology and implementation

| Component | Purpose | Important paths |
|---|---|---|
| Frontend | Upload, webcam, face overlays, results and download | `frontend/app/`, `frontend/app/prediction/` |
| Frontend API proxy | Pass requests to Python | `frontend/app/api/` |
| Backend | FastAPI endpoints and request validation | `src/age_intelligence/backend/` |
| Face detection | YuNet bounding boxes and target selection | `src/age_intelligence/inference/face_detection.py` |
| Main model | MiVOLO v2 loading and inference | `src/age_intelligence/inference/public_mivolo.py`, `mivolo_predictor.py` |
| Uncertainty | Precomputed calibration and interval logic | `artifacts/mivolo_absolute_calibration_v1/`, `src/age_intelligence/evaluation/interval_calibration.py` |
| Starting backend | Start MiVOLO-serving backend | `scripts/serve_backend.py` |
| Research code | CORAL baseline training, datasets and evaluations | `src/age_intelligence/models/`, `src/age_intelligence/data/`, `scripts/` |
| Tests | Backend and frontend verification | `tests/`, `frontend/tests/` |

**What was developed in AgeLens:** the application, Python/JavaScript integration, face selection, age-group presentation, calibrated uncertainty display, evaluation pipeline, and a trained MobileNetV2 + CORAL comparison model. **MiVOLO v2 itself was pretrained externally, not trained by this project.** The CORAL baseline is research code, not required to run the default MiVOLO demo.

## Measured results (AgeDB)

| Evaluation | Samples | Successful predictions | MAE on successful predictions | Age-group accuracy on all inputs |
|---|---:|---:|---:|---:|
| Primary: one photo per person | 362 images, 362 identities | 359 | **5.68 years** | **75.14%** |
| Supplementary: repeat photos | 10,212 images, same 362 identities | 10,173 | **5.51 years** (image MAE) | **76.05%** |

The supplementary photographs are **not a new independent group of people**. The Primary evaluation misclassified all 10 teenage examples into the young-adult group. An exploratory 120-image APPA-REAL robustness audit was also performed; those results are **not** a new independent final-test score.

The calibrated 80% and 90% intervals are **population-level coverage targets**, not an 80%/90% personal guarantee. Results can vary with pose, lighting, image quality, face detection and age group. Manually selected faces were not separately validated for interval coverage.

## Requirements

- **Windows x64**, **Python 3.11**, **Node.js 22 or 24** and **PowerShell**. This installation was checked with Python 3.11.9 and Node.js 24.19.0. Git is optional for local execution.
- Internet access for the initial dependencies and official model weights.
- The extracted project folder. No datasets are required for normal demo inference.
- The official model weights are deliberately **not included** in the project ZIP.

> Run every command below from the extracted **project root**, except where noted. Keep the two servers running in separate PowerShell windows.

## 1. Restore the included Demo Support artifacts

The project contains a small, separately checksummed support archive at `delivery/agelens-demo-support-v1.0.0.zip` (calibrators, model support files and provenance). From the root folder:

```powershell
$line = Get-Content .\delivery\SHA256SUMS.txt | Where-Object { $_ -match '  agelens-demo-support-v1\.0\.0\.zip$' }
$expected = ($line -split '\s+')[0]
$actual = (Get-FileHash .\delivery\agelens-demo-support-v1.0.0.zip -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) { throw 'Demo Support ZIP checksum mismatch' }
Expand-Archive .\delivery\agelens-demo-support-v1.0.0.zip -DestinationPath . -Force
```

The included `manifest.json` is the **Demo Support manifest**, not a list of the whole source ZIP. Never edit the calibration lock or expected hashes to work around an integrity error. The lock contains an old dataset path used only as historical research metadata; it is not needed to run the demo.

## 2. Download official weights

Run in the project root:

```powershell
New-Item -ItemType Directory -Force -Path .\artifacts\mivolo_pilot\weights\v2 | Out-Null
New-Item -ItemType Directory -Force -Path .\artifacts\models | Out-Null
Invoke-WebRequest -Uri 'https://huggingface.co/iitolstykh/mivolo_v2/resolve/e8bdd8aec21ae468cbfe73b41f52550105ad8fbf/model.safetensors' -OutFile .\artifacts\mivolo_pilot\weights\v2\model.safetensors
Invoke-WebRequest -Uri 'https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx' -OutFile .\artifacts\models\face_detection_yunet_2023mar.onnx
if ((Get-FileHash .\artifacts\mivolo_pilot\weights\v2\model.safetensors -Algorithm SHA256).Hash.ToLowerInvariant() -ne '96efb47051c038ebeec74b73b4253c5fd000433e5afcab7deee0bd8f3fa7bf18') { throw 'MiVOLO checksum mismatch' }
if ((Get-FileHash .\artifacts\models\face_detection_yunet_2023mar.onnx -Algorithm SHA256).Hash.ToLowerInvariant() -ne '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4') { throw 'YuNet checksum mismatch' }
```

The MiVOLO weight file is about 115 MB. If downloads fail, check connection/TLS permissions; do not disable certificate checks or substitute unverified files.

## 3. Install Python dependencies and start Backend

```powershell
py -3.11 -m venv artifacts\mivolo_pilot\environment
.\artifacts\mivolo_pilot\environment\Scripts\python.exe -m pip install -r requirements-demo.txt
.\artifacts\mivolo_pilot\environment\Scripts\python.exe -m pip check
.\artifacts\mivolo_pilot\environment\Scripts\python.exe -B -c "import sys; sys.path.insert(0,'src'); from age_intelligence.inference.public_mivolo import load_public_binding; load_public_binding(); print('Runtime integrity: PASS')"
.\artifacts\mivolo_pilot\environment\Scripts\python.exe scripts\serve_backend.py
```

Keep this terminal open. **TensorFlow and the CORAL checkpoint are not required** for the main MiVOLO demo. The root `requirements.txt` also lists optional CORAL/TensorFlow research dependencies; use the commands above instead of installing everything from it indiscriminately.

## 4. Install and start Frontend

Open a **second** PowerShell window in the root project directory:

```powershell
Set-Location .\frontend
npm.cmd ci --ignore-scripts
npm.cmd run build
npm.cmd start
```

Open **http://127.0.0.1:3000/prediction/photo**. Upload an image, click another detected face if present, check the age and intervals, and try downloading the result. The browser will ask permission to use a webcam. For development, `npm.cmd run dev` can be used instead of `npm.cmd run build` and `npm.cmd start`.

To stop each server press **Ctrl+C** in its PowerShell window. If the port is occupied, check which process uses it rather than ending unrelated applications.

## 5. Tests (optional)

Frontend (in the `frontend` folder):

```powershell
npm.cmd test
```

Python tests (from the project root, after restoring support and weights):

```powershell
.\artifacts\mivolo_pilot\environment\Scripts\python.exe -B -m unittest discover -s tests -v
```

Tests use synthetic records and temporary files. Optional CORAL/TensorFlow and historical-artifact tests are skipped when their deliberately excluded prerequisites are absent. A skipped test is not a pass. Do not run protected final evaluation scripts as part of setup.

With both servers running on ports 8000 and 3000, verify real inference, both interval levels, proxy parity, alternate face selection and invalid requests:

```powershell
.\artifacts\mivolo_pilot\environment\Scripts\python.exe -B scripts\smoke_public_demo.py
```

This smoke check uses bundled AI-generated UI artwork and writes ignored fixtures/results under `artifacts/local_verification/`. It tests execution, not age accuracy. See [Windows verification and packaging changes](docs/windows_verification.md) for the executed checks and limitations.

## Datasets and research scripts

- **UTKFace:** used for training the in-project MobileNetV2/CORAL comparison baseline.
- **AgeDB:** used for fixed age-estimation evaluation.
- **APPA-REAL:** used for development and exploratory robustness analysis.

Large datasets, raw photos, research outputs, trained optional CORAL checkpoints and historical reports are **not included in Git**. They can be transferred or obtained separately where permitted. The main MiVOLO demo works without them. Not all historical experiments can be reproduced solely from this lightweight source package.

For separately transferred datasets, copy `config/datasets.local.example.ps1` to `config/datasets.local.ps1` and dot-source it from the project root. The ignored local file resolves `datasets/AgeDB/images` and `datasets/appa-real-release/appa-real-release`; pass the variables to research scripts' `--images-root` or `--dataset-root` arguments. UTKFace must be obtained separately. This configuration does not edit historical path records or authorize retraining/final evaluation. Keep CORAL in a separate environment using the root research requirements.

## Source distribution

Repository: [AgeLens source](https://github.com/Hedi-source/Age-Intelligence-Intelligent-Age-Estimation-and-Facial-Robustness), branch `main`. This is an independent source import with no previous Git history. Access follows the repository's existing visibility setting.

The small Demo Support ZIP and its checksum are tracked under `delivery/`. The extracted `artifacts/` directory, downloaded weights, datasets, environments and generated outputs are ignored. Restore support using step 1 after cloning. `.gitattributes` preserves exact file bytes so Git line-ending conversion cannot invalidate runtime integrity pins.

## Licenses, model sources and important limitations

- **Project-owned code and documentation:** MIT, subject to the scope in [`LICENSE`](LICENSE) and [`docs/license_scope.md`](docs/license_scope.md).
- **MiVOLO v2 weights/model card:** **CC-BY-NC-4.0**, including noncommercial restrictions. [Official MiVOLO model](https://huggingface.co/iitolstykh/mivolo_v2), [paper](https://arxiv.org/abs/2403.02302), [code](https://github.com/WildChlamydia/MiVOLO).
- **MiVOLO upstream code:** Apache-2.0; original notice at `artifacts/mivolo_pilot/upstream/LICENSE`.
- **YuNet detector:** OpenCV Zoo pinned [source and license](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet).
- **Datasets:** [UTKFace](https://susanqq.github.io/UTKFace/), [AgeDB](https://ibug.doc.ic.ac.uk/resources/agedb/), [APPA-REAL](https://chalearnlap.cvc.uab.cat/dataset/26/description/). Dataset images are not distributed here.
- See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`docs/licenses_and_sources.md`](docs/licenses_and_sources.md), and [`docs/ui_asset_provenance.md`](docs/ui_asset_provenance.md) for attribution and artwork conditions. Project MIT licensing **does not** relicense external models, images or datasets.

**Responsible use:** AgeLens estimates visual age, not verified chronological age. It must not be used for legal age checks, medical decisions, policing, hiring or other consequential decisions. Predictions and interval coverage are not guaranteed for every person or photograph.
