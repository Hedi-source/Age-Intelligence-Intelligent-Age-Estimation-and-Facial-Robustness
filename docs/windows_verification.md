# Windows installation verification — 11 December 2026

## Environment

Windows 11 Pro x64; Intel Core i5-1035G7 (4 cores), approximately 8 GB RAM,
Intel Iris Plus graphics. Python 3.11.9, Node.js 24.19.0, Git 2.56.0.
CPU PyTorch 2.5.1+cpu and torchvision 0.20.1+cpu are installed in the
project-local MiVOLO environment. TensorFlow and the CORAL checkpoint are absent.
`pip check` and the public runtime integrity binding pass. Both official weights,
all bundled support files, calibration files and runtime source pins match their
original SHA-256 values. No calibration or model architecture was changed.

## Executed tests

- Python unittest discovery: **122 passed / 129 total; 7 skipped; no failures**.
  Four skipped tests require optional TensorFlow, one requires a CORAL checkpoint,
  one requires the excluded final evaluation protocol, and one checks the complete
  excluded historical research inventory. These skips are not passes.
- Frontend Node test runner: **16 passed / 16 total**.
- Next.js 16.4.6 production build: passed; lockfile installation reported no
  dependency vulnerabilities at installation time.
- Real FastAPI startup, YuNet detection and MiVOLO CPU inference: passed without
  CORAL or TensorFlow. Both 80% and 90% calibrated interval levels returned.
- Live Next.js proxy: response identical to direct backend inference; alternate
  face ID accepted and prediction recalculated. Invalid selection returns 409;
  undecodable bytes and malformed uploads return 400; no-face input returns no age.
- Browser: upload, loading state, face box, clicking another face, age-group and
  interval display, navigation, original Blob preview, low-resolution notice,
  desktop layout and mobile layout at 390 × 844 checked against the real backend.
- Chrome result download: completed; PNG decoded and visually inspected at
  **1080 × 720**. The embedded browser's download event was unavailable, so the
  download was verified in Chrome instead.
- Physical webcam capture: **not verified**; the embedded browser did not complete
  camera access. No physical-camera success is claimed.

Smoke fixtures are composed only from bundled AI-generated UI artwork; no research
dataset or final-test image was opened for these inference checks. Example native
outputs: single portrait 28.2734 years, group default 54.6156 years, alternate face
28.5072 years. These are execution examples, **not measured age-accuracy scores**.
Locked final evaluations and training were not rerun. Unit tests of evaluation
guards/metrics use temporary synthetic records and mocked predictors.

## Packaging corrections

| Files | Reason |
|---|---|
| `requirements-demo.txt`, MiVOLO requirements comment | Provide one pinned demo entry point; distinguish it from the optional CORAL environment. |
| `.gitattributes` | Preserve exact source bytes across Windows Git checkouts for integrity verification. |
| `.gitignore` | Exclude secrets, local dataset configuration, environments, datasets, model weights, caches and verification outputs. |
| `config/datasets.local.example.ps1` | Resolve separately transferred dataset paths relative to the project; local copy is ignored. |
| Five Python test files | Explicitly skip excluded research prerequisites; isolate the CORAL launcher dispatch test from a real CORAL environment. No runtime source was altered. |
| `scripts/smoke_public_demo.py` | Reproduce real API/proxy checks without dataset access or locked evaluations. |
| `README.md`, this document | Describe the verified installation, tests, independent source distribution and remaining limits. |

The Demo Support ZIP remains byte-for-byte unchanged and includes its upstream
licenses and calibration provenance. Restore it after cloning; extracted artifacts,
weights and datasets are not committed. Historical path strings in protected
artifacts are retained as provenance. The source repository uses independent Git
history and retains the target repository's existing private visibility.
