# Open-source integration audit (Phase 4)

Every third-party model, library and dataset Kinvox uses or considered, with what it does for
us, how it was obtained, and why it was accepted or rejected. Constraints applied throughout:
known provenance, a pinned hash for every model artifact (`backend/app/authn/registry.py`,
verified before load), no weights from unofficial mirrors, no custom cryptography, no
dependency that cannot be obtained from this environment marked as anything but BLOCKED.

Network reachable from the build environment: PyPI, `raw.githubusercontent.com`, GitHub
release assets, apt. **Not** reachable: Hugging Face Hub (`huggingface.co`, `hf.co`), Zenodo,
`asvspoof.org`, Edinburgh DataShare, `dl.fbaipublicfiles.com`, `download.pytorch.org`,
`openaipublic`, `alphacephei.com`. Anything hosted only on those is BLOCKED here, whatever its
licence.

Status key: **ACCEPTED** (in the product), **HARNESS** (evaluation only, never shipped),
**METHOD** (methodology re-implemented, code not copied), **REJECTED**, **BLOCKED**.

## 1. Speaker verification

| Candidate | Status | Role | Licence | Artifact / provenance | Notes |
|---|---|---|---|---|---|
| Resemblyzer 0.1.4 (GE2E LSTM, 256-d) | ACCEPTED (incumbent) | `ResemblyzerEmbedder`, all Phase 1-3 calibration | Apache-2.0 (repo); PyPI metadata says UNKNOWN, repo LICENSE is Apache | PyPI wheel, weights inside the package, sha256 `39373b86…` pinned | 2019 model, trained on VoxCeleb/LibriSpeech-era data. EER on our clean dev set 2.6 %; clone acceptance is the problem (docs/EVALUATION.md) |
| 3D-Speaker CAM++ VoxCeleb (ONNX) | REJECTED after measurement (kept in registry, not recommended) | `SherpaSpeakerEmbedder("campplus-voxceleb")` | Apache-2.0 (3D-Speaker, Alibaba); export by k2-fsa | GitHub release `k2-fsa/sherpa-onnx` `speaker-recongition-models`, 28 MB, sha256 `357a834f…` pinned | On 8 LibriSpeech speakers with raw 16 kHz input: genuine median 0.60 but minimum 0.06, impostor max 0.34, FRR 38 % at FAR 0.5 %; with VAD-trimmed input impostors reach 0.87. Either the ONNX export expects a feature normalisation this pipeline does not apply, or the model is fragile on read speech; not investigated further. Full numbers in docs/EVALUATION_PHASE4.md §2 |
| NVIDIA NeMo TitaNet-large (ONNX) | ACCEPTED as challenger (evaluation) | `SherpaSpeakerEmbedder("titanet-large")`, `KINVOX_EMBEDDER=titanet-large` | CC-BY-4.0 (model card) | same release, 97 MB, sha256 `d51abcf3…` pinned | 192-d, VoxCeleb1/2 + Fisher + Switchboard. On the same 8 speakers: genuine median 0.82, minimum 0.64, impostor max 0.30, FRR 0 at FAR 0.5 %, insensitive to preprocessing. Attribution licence: fine for evaluation, shipping would require the attribution text in the product. Full comparison: `scripts/eval_speaker.py` |
| SpeechBrain ECAPA-TDNN (`spkrec-ecapa-voxceleb`) | BLOCKED | the Phase 4 spec's first choice | Apache-2.0 | weights only on Hugging Face Hub | Unreachable from this environment; no official mirror on GitHub releases. Not substituted with an unofficial copy |
| WeSpeaker ResNet34 / ECAPA (`*_LM` ONNX exports) | REJECTED | – | Apache-2.0 | sherpa-onnx release | The large-margin exports scored 0.86 between *different* speakers in our smoke test; unusable without their own scoring calibration, and CAM++ already covers the "modern architecture" question |
| pyannote embedding, NVIDIA ECAPA, Titanet-small | not pursued | – | – | Hugging Face / NGC only | BLOCKED hosts |

The `Embedder` protocol in `backend/app/voice.py` (name, hash, `embed(wav, sr)`) is the
abstraction the spec calls `SpeakerVerifier`; the engine, the voiceprint store and the
harness only see it. A voiceprint records the model that produced it, so switching embedders
means re-enrolment (`voiceprint_model_outdated`), never silent mixing.

## 2. Anti-spoofing

| Candidate | Status | Lineage (`representation / training data`) | Licence | Artifact / provenance | Notes |
|---|---|---|---|---|---|
| AASIST | ACCEPTED | raw-waveform sinc front end, graph attention / ASVspoof 2019 LA | MIT (NAVER) | `clovaai/aasist` repo at commit `a04c9863…`, 1.28 MB, sha256 `51d2d9cf…` | Phase 2 detector |
| AASIST-L | ACCEPTED | same family, 85 k params / ASVspoof 2019 LA | MIT | same repo, sha256 `814331d0…` | **Not** an independent vote: shares representation and training data with AASIST. `Lineage.independent_of()` returns False and the consensus counts them as one family (R12 stays NOT MET) |
| wav2vec 2.0 / XLS-R + AASIST (Tak et al. 2022), WavLM/HuBERT-based CMs | BLOCKED | self-supervised speech representation, a genuinely different family | Apache-2.0 / MIT code; XLS-R weights CC-BY-NC in places | SSL backbones live on Hugging Face Hub / fairseq (`dl.fbaipublicfiles.com`) | Both hosts unreachable. This is the detector family the spec asks for; until its weights can be obtained with a pinned hash it is BLOCKED and nothing is claimed for it |
| RawNet2 (ASVspoof 2021 baseline) | REJECTED | raw waveform, sinc front end / ASVspoof 2019 LA | MIT | GitHub | Same lineage as AASIST (both raw-waveform sinc models trained on the same data); would add a correlated vote, not an independent one |
| LFCC-LCNN / LFCC-GMM (ASVspoof baselines) | REJECTED for product, candidate for HARNESS | hand-crafted LFCC / ASVspoof 2019 LA | BSD (baseline code) | GitHub `asvspoof-challenge/2021` | Different representation family (spectral) but same training data; ASVspoof 2021 results show it is weak on unseen attacks. Would pass the lineage test on representation only; kept as a possible evaluation-only third opinion |
| Silero VAD | ACCEPTED (registry) | speech activity, not anti-spoof | MIT | sherpa-onnx `asr-models` release, sha256 `9e2449e1…` | Available for the replay/quality pipeline; not yet in the decision path |

## 3. ASVspoof methodology and evaluation packages

| Item | Status | Licence | Notes |
|---|---|---|---|
| ASVspoof 2019 LA / 2021 DF datasets | BLOCKED | ODC-By / CC-BY | Edinburgh DataShare and Zenodo unreachable. Our clone corpus is built locally (docs/DATASETS.md) |
| ASVspoof 2021 evaluation package (`eval-package/eval_metrics.py`, min t-DCF) | METHOD | **no LICENSE file** at package level in the cloned repo | Code not copied. Min t-DCF (2019 cost model), EER and DET curves re-implemented from the published formulas in `backend/app/authn/tdcf.py`, with a sanity test that a useless CM gives t-DCF 1.0. The harness reports EER and min t-DCF per detector where an ASV operating point is available |
| ASVspoof protocol conventions (bona fide / spoof, seen / unseen attacks, 3-way partitions) | METHOD | – | Adopted: train / calibration / final-unseen speaker partitions (`scripts/partition.py`), seen vs unseen generators, per-generator breakdown |

## 4. Speech recognition (challenge phrases)

| Candidate | Status | Licence | Artifact | Notes |
|---|---|---|---|---|
| OpenAI Whisper tiny.en / base.en via sherpa-onnx (int8 ONNX) | ACCEPTED | MIT (weights); Apache-2.0 (sherpa-onnx, k2-fsa conversion) | GitHub release `k2-fsa/sherpa-onnx` `asr-models`, sha256 `2bd6cf96…` / `475bc705…` | Runs on CPU in ~0.4 s per 5 s clip. tiny.en is the default; base.en is registered for a stronger option |
| Vosk | REJECTED | Apache-2.0 | `alphacephei.com` unreachable | Also weaker on short phrases in our tests of the small model (Phase 3) |
| whisper.cpp / faster-whisper | not needed | MIT | – | sherpa-onnx already gives ONNX runtime without a torch dependency |

## 5. Cryptographic identity

| Item | Status | Licence | Notes |
|---|---|---|---|
| `py_webauthn` 3.0.0 | ACCEPTED | BSD-3-Clause | WebAuthn registration / authentication verification, options generation, CBOR/COSE parsing. Kinvox contributes no cryptography of its own (docs/CRYPTOGRAPHIC_IDENTITY.md) |
| `cryptography` 50 | ACCEPTED (transitive + AES-GCM for voiceprints) | Apache-2.0 / BSD-3 | AES-256-GCM for biometric-at-rest; ECDSA in tests only through `softauthn.py` |
| `cbor2` | ACCEPTED (transitive) | MIT | py_webauthn dependency; used directly only by the test authenticator |
| `bcrypt` 5, `PyJWT` 2.15 | ACCEPTED | Apache-2.0, MIT | passwords / PINs, session tokens |
| Custom crypto | none | – | Rule: never |

## 6. Clone generators (evaluation corpus only, never shipped)

| Generator | Role | Licence | Provenance | Notes |
|---|---|---|---|---|
| Coqui YourTTS (multilingual multi-dataset) | calibration-fold generator | **CC BY-NC-ND 4.0** | Coqui model zip from GitHub release, sha in `docs/eval/clone_corpus_manifest.json` | Non-commercial: fine for evaluation, must never ship. No digits in its vocabulary (numbers are spelt out) |
| Coqui FreeVC (VCTK, voice conversion) | development / seen generator | MIT | Coqui zip, hashed in manifest | Voice conversion from a real utterance: closest thing to a real-time attack |
| Coqui VITS (LJSpeech, VCTK) | source speech for conversion; TTS voices in browser tests | MIT (code), datasets CC-BY / LJSpeech public domain | Coqui zips, hashed | Not used as a clone generator |
| Tortoise-TTS v2 | **Phase 4 final unseen generator family** | Apache-2.0 (code and weights) | Official GitHub release of `neonbjb/tortoise-tts` (4.5 GB across 9 files), sha256 in `/home/user/tts_models/tortoise/SHA256SUMS` and in the corpus manifest | Autoregressive + diffusion: a different model family from both YourTTS (VITS-style) and FreeVC. Slow on CPU (minutes per utterance) |
| XTTS-v2, Bark, OpenVoice, F5-TTS, CosyVoice, Fish-Speech | BLOCKED | mixed (XTTS: CPML, non-commercial) | Hugging Face only | Cannot be obtained here |
| ElevenLabs / commercial APIs | not used | – | – | Outside the "local, reproducible corpus" rule |

## 7. Datasets for genuine speech

See `docs/DATASETS.md`. LibriSpeech-derived clips obtained from GitHub-hosted mirrors with
per-file hashes; VoxCeleb, CN-Celeb and ASVspoof BLOCKED. Speaker-disjoint partitions are
derived by hash (`scripts/partition.py`), and Phase 4 adds a new final set because the Phase 3
final set was scored (docs/EVALUATION_PHASE4.md).

## 8. Application stack (unchanged)

FastAPI, SQLAlchemy 2, Alembic, psycopg 3, Pydantic, uvicorn (all MIT/BSD/Apache); React 18,
Vite, react-router (MIT); Playwright (Apache-2.0) for browser tests; numpy, soundfile,
librosa, webrtcvad, torch (BSD-style). No GPL/AGPL dependency is in the shipped set.

## 9. Things this audit found and changed

- **AASIST-L was being counted as a second detector.** Lineage metadata now marks it as the same
  family; consensus requires two *independent* families before it can ever contribute to an
  accept. With only one family obtainable, R12 remains NOT MET, honestly.
- **The ASVspoof evaluation code has no package licence**, so its metrics were re-implemented
  rather than vendored.
- **Resemblyzer's PyPI metadata says UNKNOWN licence**; the repository's LICENSE is Apache-2.0.
  Recorded here so a legal review sees it.
- **YourTTS is non-commercial**: kept strictly in the calibration fold of the evaluation
  corpus; nothing derived from its output is shipped.
- **TitaNet is CC-BY**: fine for the harness; shipping it would need attribution in the UI.

## 10. Still BLOCKED (owner action needed)

1. A self-supervised anti-spoof family (wav2vec2/XLS-R/WavLM-based) with a pinned hash from an
   official host. Without it the "two independent families" requirement cannot be met.
2. SpeechBrain ECAPA weights (Hugging Face). CAM++ stands in as the modern challenger.
3. ASVspoof 2019/2021 corpora for a standard-benchmark comparison.
4. Any real replay recordings (docs/REPLAY.md): physical collection, not a download.

---

# Phase 5 ingestion pass (Kinvox-CM)

Audit date 2026-09-25. Full per-repository notes with quoted licence lines, exact weight URLs
and import paths: `docs/eval/oss_audit_p5.md`. Every repository was shallow-cloned at the
commit listed and read, not run, before any decision.

## Availability is not one thing

Phase 4 wrote "BLOCKED" for anything it could not download. Phase 5 separates the reasons,
because only some of them stop us:

| Code | Meaning | Consequence |
|---|---|---|
| **ARCH-UNAVAILABLE** | the architecture is not documented or its code is not published | cannot build it |
| **CKPT-UNAVAILABLE** | pretrained weights are on a blocked host | train it ourselves if the other three hold |
| **DATA-UNAVAILABLE** | the training data it needs cannot be obtained or licensed | train on Kinvox data instead, or cannot train |
| **COMPUTE-INSUFFICIENT** | training needs more than 4 CPU cores / 15 GB RAM in reasonable time | smaller variant, frozen encoder, or STOP and report |
| **LICENSE-BLOCKED** | licence forbids the use (e.g. non-commercial weights in a shippable model) | evaluation-only at most |

## Projects

| Project | Commit | Code licence | Weights | Status for Kinvox | What Kinvox takes |
|---|---|---|---|---|---|
| DeepFense (`Yaselley/deepfense-framework`, PyPI `deepfense` 0.2.2) | `a00e76b` | Apache-2.0 | HF only (455 models) | CKPT-UNAVAILABLE; **not used as a dependency** | Its modular split (frontend / backend / loss / augmentation / dataset / trainer / evaluator registries, OmegaConf configs) is the pattern `kinvox_ml` follows. Not installed: it pins `torch<=2.9`, `numpy<2.2`, `scipy<1.16`, which would downgrade the whole app stack, its WavLM wrapper returns only the last layer, it has no LFCC front end, and its DDP path is NCCL/CUDA-only. |
| ASVspoof 5 baselines (`asvspoof-challenge/asvspoof5`) | `fe23d30` | no top-level licence; AASIST MIT, `a_dcf.py` MIT, fusion tool Apache-2.0, rest not stated | AASIST `best.pth` in the tree | reference only | Methodology: minDCF/actDCF/CLLR/EER for track 1, a-DCF / min t-DCF / t-EER for SASV, attack-wise breakdowns. Kinvox already runs AASIST; RawNet2 not reproduced (same sinc lineage). Metric code not copied (unlicensed). |
| SASV2 baseline (`sasv-challenge/SASV2_Baseline`) | `032f2e8` | MIT | Google Drive only | CKPT-UNAVAILABLE, DATA-UNAVAILABLE (VoxCeleb2 + ASVspoof), CUDA-only code | The idea: a single spoof-aware speaker embedding (AAM-softmax with spoof as an extra class) scored by cosine. Kinvox prototypes the same principle on frozen TitaNet + WavLM features (kinvox_ml/sasv). ECAPA-TDNN / MFA-Conformer / SKA-TDNN not trained: no VoxCeleb here. |
| SSL anti-spoofing (`TakHemlata/SSL_Anti-spoofing`, XLS-R + AASIST) | `4acaa61` | MIT | CM on Drive; XLS-R on fbaipublicfiles | CKPT-UNAVAILABLE for both | The approach (SSL front end + small back end). Kinvox uses WavLM-Large instead of XLS-R because WavLM is the SSL encoder whose weights are on a reachable host. RawBoost not copied (Kinvox has its own channel augmentation). |
| RawNet2 (`eurecom-asp/rawnet2-antispoofing`) | `e259c53` | MIT | none published | architecture available | Not reused: its sinc front end is the AASIST lineage. The Kinvox raw detector uses an unconstrained learned front end instead. |
| NII project-NN (`nii-yamagishilab/project-NN-Pytorch-scripts`) | `b529705` | BSD-3, except `sandbox/eval_asvspoof.py` t-DCF part: CC BY-NC-SA 4.0 | Zenodo | CKPT-UNAVAILABLE | LFCC and LCNN/MFM are re-implemented from the papers (kinvox_ml/features/lfcc.py, models/cm.py); nothing copied, to stay clear of the NC file next to them. |
| AASIST (`clovaai/aasist`) | `a04c986` | MIT | in repo | in production since Phase 2 | Baseline detector. |
| kNN-VC (`bshall/knn-vc`) | `c616845` | MIT; `wavlm/*.py` MIT (Microsoft) | **GitHub release v0.1** | available | WavLM-Large weights (SSL detector encoder) and the prematched HiFi-GAN (kNN-VC attack). `wavlm/WavLM.py`, `modules.py` vendored unchanged in `kinvox_ml/third_party/wavlm` with the MIT notice. |
| HuBERT-soft / acoustic model / HiFi-GAN (`bshall/*`) | `c01819f` / `8036861` / `49c16c9` | MIT | **GitHub releases** | available | Soft-VC attack generator (train family). `hubert/model.py` vendored with its MIT licence. |
| ZipVoice (`k2-fsa/ZipVoice`) | `2f7326f` | Apache-2.0 | upstream HF; **ONNX export in the sherpa-onnx `tts-models` release** | available (weights licence not stated) | Final-set zero-shot cloning generator (flow matching + Vocos). |
| sherpa-onnx TTS releases (`k2-fsa/sherpa-onnx`, `tts-models`) | release assets, hashes in `kinvox_ml/artifacts.json` | Apache-2.0 (runtime) | GitHub release | available | Piper voices (VITS), Kokoro (StyleTTS2), Kitten, Matcha (flow matching), Supertonic 3 (MIT), Pocket TTS (Kyutai; ONNX export licence **non-commercial**, evaluation-only), ZipVoice. |
| SpeechBrain ECAPA | – | Apache-2.0 | HF only | CKPT-UNAVAILABLE, DATA-UNAVAILABLE (VoxCeleb) | TitaNet-large (NeMo ONNX via sherpa-onnx) remains the modern speaker model. |
| NVIDIA NeMo TitaNet-large | release asset | CC-BY-4.0 | sherpa-onnx GitHub release | available | Speaker-identity challenger; calibrated in Phase 5 on development data. |
| wav2vec 2.0 / XLS-R / HuBERT-large (fairseq) | – | MIT (code) | fbaipublicfiles / HF | CKPT-UNAVAILABLE; training an SSL encoder from scratch is COMPUTE-INSUFFICIENT (tens of thousands of GPU-hours) and DATA-UNAVAILABLE (LibriLight etc.) | WavLM-Large (reachable) stands in for the SSL family. |
| ElevenLabs / Resemble / Pindrop-class APIs | – | proprietary | – | **not used** (Phase 5 rule: no paid detection API as the core) | – |

## What changed in the verdicts since Phase 4

- **SSL anti-spoofing is no longer blocked.** Phase 4 looked for SSL *countermeasure* checkpoints
  and found none. Phase 5 separated "encoder weights" from "classifier weights": WavLM-Large is
  on a reachable GitHub release (bshall/knn-vc v0.1, SHA-256 pinned), and the classifier head is
  trained here on Kinvox data. Status: CKPT-UNAVAILABLE for the published CMs, resolved by training.
- **Generator coverage roughly doubled**, all from GitHub releases: kNN-VC, Soft-VC, Piper,
  Kokoro, Kitten, Matcha, Supertonic, ZipVoice, Pocket TTS.
- **Real speakers never seen before** are available: 58 VCTK speakers inside the MS-SNSD
  repository (CC BY 4.0), 40 utterances each fetched. Noise for augmentation from the same
  repository (Freesound CC0 and DEMAND CC BY-SA 3.0).
- Still unavailable: ASVspoof 2019/2021/5, In-the-Wild, MLAAD, VoxCeleb (Zenodo, HF, Oxford hosts);
  XTTS, F5-TTS, CosyVoice, Fish Speech, OpenVoice, Bark (HF / S3 / ModelScope hosts). Physical
  replay recordings need physical collection.
