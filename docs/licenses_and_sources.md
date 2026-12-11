# Source, license and download register

Reviewed: 6 December 2026. This is a provenance summary, not a new license grant or a legal determination that a particular competition/prize/commercial use is permitted. Model, code, dataset, image and artwork rights are separate.

## Verified sources and restrictions

| Component | Primary source | Findings |
|---|---|---|
| MiVOLO v2 model | [Official model card](https://huggingface.co/iitolstykh/mivolo_v2) | Declares **CC-BY-NC-4.0** and proprietary/public training data. The locally pinned model card also declares this license. No external-pretraining independence claim is justified. |
| CC-BY-NC-4.0 | [Creative Commons deed](https://creativecommons.org/licenses/by-nc/4.0/) | Attribution/noncommercial conditions and other applicable requirements must be respected; access alone does not grant commercial use. |
| MiVOLO upstream code | [Pinned LICENSE](https://github.com/WildChlamydia/MiVOLO/blob/37475e3f8818b5f22448003feec3e64b01bfb188/LICENSE) | **Apache-2.0**, distinct from the checkpoint license. Preserve LICENSE/notices with downloaded/redistributed code. |
| YuNet | [Pinned model-directory LICENSE](https://raw.githubusercontent.com/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/LICENSE) | **MIT**, copyright Shiqi Yu. This refers to this directory, not every OpenCV or application component. |
| UTKFace | [Official description and License Claim](https://susanqq.github.io/UTKFace/) | Noncommercial research; images belong to original owners. Source says algorithm-estimated labels are human-checked. No assumption of verified birth-date labels. |
| AgeDB | [Official access and terms](https://ibug.doc.ic.ac.uk/resources/agedb/) | Noncommercial research, citation and restrictions on copying/publishing annotations and commercial use of annotations/derived data. Obtain access/password through the authors' procedure. Do not upload images or identity-bearing annotations. |
| APPA-REAL | [Official dataset page](https://chalearnlap.cvc.uab.cat/dataset/26/description/) | Official train/validation/test structure, real/apparent labels, archive link and paper citations are documented. No explicit broad redistribution license was established from that reviewed page; clarify intended use with the source if needed. |
| Original project code | Repository root reviewed locally | Owner explicitly chose **MIT** for project-owned code/documentation on 8 December 2026; see [LICENSE](../LICENSE) and [scope/exclusions](license_scope.md). No third-party component is relicensed. |
| Frontend artwork | Frontend provenance | Owner confirms AI-assisted creation of the five imported WebP assets and authorizes their publication. See [verified facts, testimony and limits](ui_asset_provenance.md). The specific `moon-waves.png` disclosure is separate; images are not covered by the MIT code license. |
| CORAL baseline/framework assets | Baseline provenance, [MobileNetV2 reference](https://arxiv.org/abs/1801.04381) | In-house training does not erase UTKFace, ImageNet-initialization or dependency terms. This review does not certify every transitive framework/weight license or add a new grant for the baseline file. |

The project is prepared as a noncommercial research/competition prototype. Competition-specific terms, sponsorship, prize conditions, later commercial reuse and redistribution require appropriate rights review; no blanket eligibility ruling is made here. Public downloads are not authorization to redistribute face images.

## AI-Generated Visual Asset

Provenance addendum recorded on 7 December 2026, based on the project owner's explicit confirmation. The generation session itself was not independently audited.

- **Asset:** `frontend/public/moon-waves.png`
- **Generator:** OpenAI ChatGPT
- **Purpose:** Decorative AgeLens UI artwork
- **Origin:** AI-generated image
- **Disclosure:** Not wholly human-created
- **Applicable terms:** [OpenAI Terms of Use](https://openai.com/policies/terms-of-use/) and [Sharing & Publication Policy](https://openai.com/policies/sharing-publication-policy/). The [Europe Terms of Use](https://openai.com/policies/eu-terms-of-use/) apply where relevant to the user's location and service agreement; no particular regional agreement is inferred here.
- **Third-party rights:** Still subject to applicable law and third-party rights.
- **Endorsement:** No endorsement by or affiliation with OpenAI is claimed.

Asset SHA-256: `6129dfae3c11ab716ea7ba5bc0df0367b8f0c92fd61a2de9b97be252baf57256`.

This disclosure records the owner-confirmed origin of this one asset. It does not assign CC0, MIT or any other new license, promise exclusivity or copyright eligibility, or claim legal ownership beyond what the applicable terms and law establish. It does not extend to other images. The three official policy pages were reviewed on 7 December 2026; applicable terms remain authoritative and this record is not a blanket legal clearance for every future use.

## Pinned acquisition links

- [MiVOLO code at the selected revision](https://github.com/WildChlamydia/MiVOLO/tree/37475e3f8818b5f22448003feec3e64b01bfb188).
- [MiVOLO v2 checkpoint at the selected revision](https://huggingface.co/iitolstykh/mivolo_v2/resolve/e8bdd8aec21ae468cbfe73b41f52550105ad8fbf/model.safetensors).
- [Pinned YuNet checkpoint](https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx).
- [UTKFace dataset/download page](https://susanqq.github.io/UTKFace/).
- [AgeDB dataset/download/access page](https://ibug.doc.ic.ac.uk/resources/agedb/).
- [APPA-REAL official archive](https://data.chalearnlap.cvc.uab.cat/AppaRealAge/appa-real-release.zip).

The [download script](../scripts/prepare_mivolo_pilot.py) records source revision `37475e3f8818b5f22448003feec3e64b01bfb188` and v2 revision `e8bdd8aec21ae468cbfe73b41f52550105ad8fbf`. Its historical V1 links did not supply usable weights in the pilot; no V1 superiority/comparison claim is made. Do not bypass quota pages or replace absent checkpoints with random weights.

## Link checks and their limits

The live MiVOLO model card, pinned Apache license, pinned YuNet MIT license, UTKFace, AgeDB and APPA description pages were examined through the web reader. Model-card metadata and the model's stored pinned card agree on CC-BY-NC-4.0.

Read-only HTTP HEAD checks returned **200** for the MiVOLO model card, pinned v2 checkpoint, UTKFace page, AgeDB page, APPA page and official APPA archive. HEAD followed redirects without downloading dataset/model bodies; it is not content/hash validation or a guarantee of future access. The exact local weight is independently pinned by SHA-256 in the deployment contract.

The local Python HTTP client could not validate the certificate chain for the GitHub LICENSE and GitHub YuNet checkpoint URLs. Those checks are **not reported as successful**; no TLS verification was disabled. The official license content was readable through the web reader. Revision-specific Hugging Face README/tree routes also failed in that reader, while its live model card and the pinned checkpoint HEAD check succeeded. These differences are recorded, not silently turned into broken-link or availability claims.

## Scientific references

- [MiVOLO: Multi-input Transformer for Age and Gender Estimation](https://arxiv.org/abs/2307.04616).
- [Beyond Specialization: Assessing the Capabilities of MLLMs in Age and Gender Estimation](https://arxiv.org/abs/2403.02302) — the publisher-linked paper describing the updated MiVOLO model; use its source citation metadata.
- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381).
- [Rank consistent ordinal regression for neural networks with application to age estimation](https://arxiv.org/abs/1901.07884).
- [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511).
- AgeDB citation and paper are provided by its [official dataset page](https://ibug.doc.ic.ac.uk/resources/agedb/).
- APPA-REAL's [official page](https://chalearnlap.cvc.uab.cat/dataset/26/description/) requests citation of Agustsson et al., *Apparent and real age estimation in still images with deep residual regressors on APPA-REAL database*, FG 2017. Its extended-annotation citation is separate; those extended labels were not substituted for the frozen human audit labels.

Paper benchmark numbers are not this project's results. Exact project measurements, denominators and limitations are indexed separately in scientific evidence.

## Owner release authorization — 8 December 2026

The owner authorizes publication of project-owned/control-rights code, documentation, original UI assets and approved project-created artifacts for this release. The owner explicitly chose MIT for original code and documentation and confirmed AI-assisted creation of the five listed WebP assets. See [license scope](license_scope.md) and [asset provenance](ui_asset_provenance.md). This consent does not establish unknown third-party ownership or expand upstream licenses.

## Release link recheck — 8 December 2026

Read-only HTTP HEAD requests returned 200 for the live MiVOLO card, pinned v2 checkpoint, pinned YuNet checkpoint, UTKFace page, AgeDB page, APPA-REAL page and official APPA archive. No model or dataset body was downloaded for these checks, and TLS verification was not disabled. These later successes do not rewrite the historical 6 December client failures above. Link availability does not establish redistribution permission or prove remote file integrity; the runtime independently verifies the approved local hashes. The official MIT text and MiVOLO model-card restrictions were also reviewed through the web reader.
