# Kinvox-CM v1: an open, locally trained voice countermeasure

Kinvox-CM is the voice-security stack built in Phase 5. It is open (every component is
inspectable source plus hash-pinned weights), locally runnable on a 4-core CPU, reproducible
from the commands below, and replaceable piece by piece. It sits beside, not instead of, the
Phase 4 trusted-device path: a passkey confirmation proves a device answered; Kinvox-CM gives
evidence about the audio. Neither substitutes for the other (docs/TRUST_MODEL.md).

Results: docs/EVALUATION_PHASE5.md. Security bar: docs/KINVOX_CM_SECURITY_BAR.md.

**Final result (frozen `eb8028a`, scored once): bar NOT MET.** Unseen ZipVoice clones pass the
complete decision 20.9 % of the time and 27 of 30 final speakers are defeated at least once;
impostor acceptance 1.5 %; telephone genuine acceptance 60 %. Met: clean, codec and noise
genuine acceptance, challenge-phrase clones (3.0 %), unseen non-cloning synthetic (0 / 25,200).

## Architecture

```
audio (16 kHz)
  |- speaker identity ........ Resemblyzer (baseline), TitaNet-large (NeMo, ONNX)       identity evidence
  |- raw-waveform CM ......... RawResNet: learned strided conv front end + SE-ResNet     trained here
  |- spectral CM ............. LFCC + LCNN (max-feature-map)                             trained here
  |- SSL CM .................. WavLM-Large frozen, layers 0-12 pooled + learned head      head trained here
  |- AASIST, AASIST-L ........ ASVspoof 2019 LA checkpoints (Phase 2 baseline)           reused
  |- channel / quality ....... app/authn/quality.py (Phase 2)
  |- challenge ............... Whisper transcript vs issued phrase (Phase 3/4)
  |- replay .................. none: REPLAY_UNKNOWN (no physical recordings)
  v
fusion (kinvox_ml/fusion/fuse.py): monotonic, missing-aware logistic regression, fitted on calib-b
  v
decision (kinvox_ml/policy.py): speaker >= tau_spk AND fused CM < tau_cm AND all required
detectors present AND audio usable
```

Lineage (the engine treats detectors as independent only when both the representation and the
training data differ):

| Detector | Representation | Training data |
|---|---|---|
| AASIST / AASIST-L | raw waveform, sinc filterbank | ASVspoof 2019 LA |
| RawResNet | raw waveform, learned unconstrained filters | Kinvox-P5 TRAIN families |
| LCNN | linear cepstrum (LFCC) | Kinvox-P5 TRAIN families |
| SSL head | WavLM-Large hidden states | Kinvox-P5 TRAIN families (encoder: 94k h self-supervised) |

The three Kinvox-CM detectors share training data, so by the lineage rule they are not
independent of each other; whether they *behave* independently is measured (error
correlation in docs/EVALUATION_PHASE5.md). Each is independent of AASIST.

## Data

- Registry and licences: docs/DATASETS.md (Phase 5 section) and `kinvox_ml/registry.py`.
- Speaker partition (`kinvox_ml/partitions/speakers_v1.json`, committed before generation):
  30 never-used VCTK speakers FINAL; LibriSpeech speakers TRAIN/CALIB only.
- Generator partition by architecture family: TRAIN = VITS, SSL-bottleneck VC, HuBERT-soft VC,
  AR+diffusion; CALIB = retrieval VC (kNN-VC), StyleTTS2 (Kokoro), Kitten; FINAL = flow matching
  (ZipVoice, Matcha, Supertonic) and continuous-latent AR LM (Pocket TTS). FINAL vocoders (Vocos,
  codec decoder, Supertonic's) appear nowhere in TRAIN or CALIB.
- Sub-splits: train-fit (weights), train-val (early stopping, SASV fitting), calib-a (model
  selection and error analysis), calib-b (fusion and thresholds). Speaker-disjoint.
- Preprocessing identical for both classes: resample to 16 kHz, trim leading/trailing silence
  at 35 dB, windows of 2-4 s, no tiling or zero padding in the data (padding exists only inside a
  batch and is masked).

## Reproduce

All commands from `backend/` with the app virtualenv; the Coqui generators run in a separate TTS
environment. Paths: `KINVOX_P5_MODELS` (weights), `KINVOX_P5_DATA` (generated audio).

```bash
# 0. weights (GitHub releases; SHA-256 in kinvox_ml/artifacts.json) and MS-SNSD subset
#    see docs/OPEN_SOURCE_INTEGRATIONS.md for the URLs
# 1. development corpus (TRAIN + CALIB generator families only)
python -m kinvox_ml.attacks.build_dev_corpus sherpa
KINVOX_GEN_THREADS=2 python -m kinvox_ml.attacks.build_dev_corpus softvc
KINVOX_GEN_THREADS=2 python -m kinvox_ml.attacks.build_dev_corpus knnvc
python -m kinvox_ml.attacks.build_dev_corpus coqui-jobs
/path/to/ttsvenv/bin/python kinvox_ml/attacks/run_coqui_jobs.py p5_data/gen/coqui_jobs.json /path/to/tts_models
# 2. manifest and window banks
python -m kinvox_ml.manifest build
python -m kinvox_ml.build_banks            # train (3 variants), calib (7 named conditions)
# 3. features
python -m kinvox_ml.features.extract_ssl train && python -m kinvox_ml.features.extract_ssl calib
python -m kinvox_ml.speaker.embed train && python -m kinvox_ml.speaker.embed calib
python -m kinvox_ml.evaluation.score_baselines calib
# 4. train (configs in kinvox_ml/configs/), each run writes runs/<id>/experiment.json
python -m kinvox_ml.training.run kinvox_ml/configs/sslhead.json
python -m kinvox_ml.training.run kinvox_ml/configs/lcnn.json
python -m kinvox_ml.training.run kinvox_ml/configs/rawresnet.json
# 5. development report, fusion, champion bundle
python -m kinvox_ml.evaluation.dev_report --bank calib --train-bank train --run ... --out ...
# 6. freeze, then (only then) the final corpus and the final run
python -m kinvox_ml.freeze write
python -m kinvox_ml.attacks.build_final_corpus sherpa   # refuses without FROZEN.json
```

Every training run records: experiment id, git commit, architecture and lineage, parameter
count, initialisation seed and hash, manifest hash, bank index hash, augmentation settings,
optimiser, learning rate, schedule, epochs, early stopping, batch size, final model hash,
checkpoint hash, metrics per epoch, hardware and runtime (`kinvox_ml/training/run.py`,
EXPERIMENT_FIELDS; enforced by tests).

## Current champion (development selection)

Bundle `b443d1b5652a` (`backend/kinvox_ml/champion/bundle.json`): SSL head (seed 11) + RawResNet
(seed 13), monotonic fusion fitted on calib-b, TitaNet-large speaker check, tau_cm at 5 % bona
fide rejection and tau_spk at 0.5 % impostor acceptance, both on calib-b. LCNN, AS-norm, extra
SSL seeds, a hard-negative SSL head and a lower-learning-rate RawResNet were all tried and
rejected by the promotion rule; the full history and reasons are in
`backend/kinvox_ml/champion/history.json` and docs/EVALUATION_PHASE5.md.

Using it from the app (research only, off by default):

```python
from app.authn.kinvox_cm import load_kinvox_cm
det = load_kinvox_cm()            # UnavailableDetector if the bundle, a checkpoint or WavLM is missing or altered
res = det.score(wav16k)           # res.probability = fused P(spoof); res.detail has fused_logit, tau_cm, per-detector logits
```

It is deliberately not registered in `app/authn/antispoof.py`: that file is part of the Phase 4
frozen policy fingerprint, and the app's decision policy is unchanged in Phase 5.

## Compute plan (4 CPU cores, 15 GB RAM, no GPU)

Estimated before training, measured values in docs/EVALUATION_PHASE5.md:

| Step | Estimate | Basis |
|---|---|---|
| WavLM-Large pooled features | ~0.7 s per 4 s window (12 layers) | timed on this machine |
| LCNN training step | ~2-4 s per batch of 32 x 2.5 s crops | timed (under load) |
| RawResNet training step | ~2-3 s per batch of 32 x 2.5 s crops | timed (under load) |
| SSL head training | seconds per epoch (cached features, 0.5 M parameters) | – |
| Disk | window banks ~1-2 GB float16, SSL features ~0.8 GB | 64,000 x 2 B per window; 13 x 2048 x 2 B per window |

Measured: WavLM-Large pooling 0.52-0.65 s per 4 s window with 2 threads (about 2 h per
10,000-window bank); SSL head training 56 s; RawResNet 16 min; LCNN 28 min; AASIST scoring
about 1 s per window per 2-thread process; the app adapter scores a clip in 4-6 s on a busy CPU.
Disk: each window bank ~1.4 GB of float16 audio plus ~0.6 GB of SSL statistics.

What is deliberately not done: fine-tuning WavLM (COMPUTE-INSUFFICIENT on CPU: 316 M
parameters), training ECAPA/MFA-Conformer SASV models (DATA-UNAVAILABLE: VoxCeleb), and any
paid compute. If a result needed GPU training, Phase 5 would stop and report the estimate
instead of spending.
