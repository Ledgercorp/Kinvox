# Evaluation data: sources, licences, what could and could not be obtained

Nothing under `backend/eval_data/` is committed. `SOURCES.json` and `MANIFEST.json` in that
folder record where every file came from; this page is the human-readable version.

## Obtained and used

| Set | Role | Source | Licence | Notes |
|---|---|---|---|---|
| LibriSpeech test-other, 10 speakers × 10 utterances | A/B genuine; 10 clone targets | Copy inside the Resemblyzer repo (`audio_data/`) | CC BY 4.0 | Read audiobook speech, 16 kHz FLAC. Clean, not conversational. |
| LibriSpeech train-clean-100, 251 speakers × 1 utterance | B impostors; 28 promoted to clone targets (first 8 s = enrollment, remainder = one genuine trial) | same | CC BY 4.0 | |
| "dt" real/clone set: 12 real excerpts, 6 YouTube voice clones (~2019) | 1 clone target, C (manual generator) | Resemblyzer repo `audio_data/donald_trump` | unstated | Local evaluation only; pinned to the final fold. |
| **YourTTS clones** of every clone target: 6 scam lines + 3 challenge phrases each | C (seen generator), Cq | Generated locally with Coqui YourTTS (GitHub release `v0.10.1_models`, sha256 `7cd88d2d…`) from the target's enrollment clip | Model: CC BY-NC-ND 4.0 | Zero-shot TTS cloning, VITS-based, 2022. Used only to evaluate; never shipped, never committed. |
| **FreeVC clones** of final-fold targets (and train fold) | C (unseen generator), Cq | LJSpeech-VITS speaks the text; FreeVC24 (release `v0.13.0_models`, sha256 `fe0a735f…`) converts it to the target voice | MIT | Voice conversion, WavLM-based, 2022. Never present in the calibration fold. |
| VCTK-VITS, 24 speakers × 3 lines; LJSpeech-VITS, 6 lines | D synthetic, no target | Coqui releases `v0.6.1_models` (sha256 `ad753e52…`, `061ed890…`) | Apache-2.0 | |
| espeak-ng formant voices | D toy, and ASR smoke tests | `espeak-ng` (apt) | GPL-3.0 | Excluded from every validation decision. |

Channel conditions are simulated on top of every clip: telephone (8 kHz, 300–3400 Hz, μ-law),
Opus ~7 kbps, MP3 ~27 kbps, pink noise at 20 and 10 dB SNR.

## Researched, not obtainable from this environment

All of these are hosted on Zenodo, Edinburgh DataShare, Hugging Face or the ASVspoof site,
none of which the environment's network policy allows. Licences were checked from the
published terms so they can be fetched later where the network permits.

| Dataset | What it would give | Licence | Host |
|---|---|---|---|
| ASVspoof 2019 LA / PA | 2019-era TTS/VC spoofs of VCTK speakers (LA); replays through 27 device/room setups (PA) | ODC-By 1.0 | Edinburgh DataShare |
| ASVspoof 2021 LA / DF | Codec-transmitted spoofs (LA); 600k+ deepfakes incl. compressed (DF) | ODC-By 1.0 / CC BY 4.0 | Zenodo |
| ASVspoof 5 | Crowdsourced speakers, modern TTS/VC, adversarial attacks | CC BY 4.0 | Zenodo |
| In-the-Wild (Müller et al. 2022) | Real-world celebrity deepfakes from the web | CC BY-NC 4.0 (research) | deepfake-total.com |
| WaveFake | Vocoder-based fakes of LJSpeech/JSUT | CC BY-SA 4.0 | Zenodo |
| MLAAD | Multi-language, 50+ TTS systems | CC BY-NC 4.0 | Hugging Face |
| CodecFake | Neural-codec-based fakes | CC BY 4.0 | Hugging Face |
| VoxCeleb1 test | Real conversational speech, many speakers, real channels | CC BY 4.0 (metadata); audio from YouTube | Oxford VGG |
| ReMASC / ASVspoof 2017 | Replay recordings through phones and rooms | research licences | Zenodo / DataShare |

## Categories and what is missing

| Category | Status |
|---|---|
| A, B genuine | Present (read speech only). |
| C clone of enrolled speaker | Present: 2 open-source 2022 generators. Missing: 2024+ zero-shot systems and commercial services. |
| D synthetic other speaker | Present. |
| E replayed genuine | **Missing.** Requires physical re-recording or a replay dataset. |
| F replayed clone | **Missing.** |
| G compressed/noisy C–F | Present for C/D (simulated), missing for E/F. |
| Real phone calls, real families, children, elderly voices, within-family impostors | **Missing.** |

## Legal notes

- LibriSpeech (CC BY 4.0) requires attribution: "LibriSpeech ASR corpus, Panayotov et al.".
- YourTTS is CC BY-NC-ND. Kinvox uses it only to generate local test audio for a security
  evaluation; the model and its output are not distributed, sold or shipped with the product.
  A commercial evaluation pipeline should replace it with a permissively licensed cloner.
- The "dt" clips have no stated licence; they stay on the evaluation machine.

---

# Phase 5 (Kinvox-CM) dataset registry

Machine-readable sources: `backend/kinvox_ml/registry.py` (REAL_SOURCES, GENERATORS),
`backend/kinvox_ml/artifacts.json` (model hashes), `backend/kinvox_ml/partitions/speakers_v1.json`
(speaker splits), and the clip manifest `backend/p5_data/manifest_v1.jsonl` (+ `.sha256`), which
records for every clip: label, speaker, voice, generator, architecture/vocoder family, split,
licence and a content hash. Audio is not committed.

## Real human speech

| Name | Version / source | Licence | Speakers | Clips used | Language / rate | Permitted use in Kinvox-CM |
|---|---|---|---|---|---|---|
| LibriSpeech subsets | test-other (10 × 10) + train-clean-100 (251 × 1), copied in the Resemblyzer repository | CC BY 4.0 | 261 | all | en, 16 kHz, read audiobooks | train + calibration (never final: every one was scored in Phase 3/4) |
| VCTK56 via MS-SNSD | `microsoft/MS-SNSD` clean_train, Valentini 56-speaker VCTK subset (58 ids present), first 40 utterances per speaker | CC BY 4.0 (VCTK) | 58 | 2,320 | en (UK accents), 16 kHz, read sentences, studio | 18 train, 10 calibration, **30 final** |
| MS-SNSD noise | `microsoft/MS-SNSD` noise_train | Freesound CC0 and DEMAND CC BY-SA 3.0 | – | 129 | 16 kHz | augmentation only |
| Resemblyzer "dt" | YouTube excerpts | not stated | 1 | – | – | **excluded** |

## Synthetic speech and voice conversion (generator zoo)

Lineage recorded on three axes; the split is decided per **architecture family**.

| Generator | Architecture family | Vocoder | Cloning? | Split | Licence | Output use |
|---|---|---|---|---|---|---|
| YourTTS | VITS | HiFi-GAN | yes | TRAIN | CC BY-NC-ND 4.0 | training data only (output never shipped) |
| VCTK-VITS, LJ-VITS | VITS | HiFi-GAN | no | TRAIN | Apache-2.0 | training |
| Piper (5 voices) | VITS | HiFi-GAN | no | TRAIN | MIT / voice cards | training |
| FreeVC | SSL-bottleneck VC (WavLM) | HiFi-GAN | yes | TRAIN | MIT | training |
| Soft-VC | HuBERT-soft VC (any-to-one, LJ voice) | HiFi-GAN | no | TRAIN | MIT | training |
| Tortoise v2 | AR transformer + diffusion | UnivNet | yes | TRAIN (Phase 4 clips) | Apache-2.0 | training |
| kNN-VC | retrieval VC (WavLM kNN) | HiFi-GAN (prematched) | yes | CALIB | MIT | calibration and model selection only |
| Kokoro | StyleTTS2 | iSTFTNet | no | CALIB | Apache-2.0 | calibration only |
| Kitten | not documented | not documented | no | CALIB | Apache-2.0 | calibration only |
| ZipVoice (distill) | flow matching | Vocos | yes | **FINAL** | Apache-2.0 (code) | final evaluation only |
| Pocket TTS | AR LM over continuous codec latents | neural codec decoder | yes | **FINAL** | **non-commercial** (ONNX export) | final evaluation only |
| Matcha | flow matching | Vocos | no | **FINAL** | Apache-2.0 | final evaluation only |
| Supertonic 3 | flow matching | own vocoder | no | **FINAL** | MIT | final evaluation only |
| espeak-ng | formant | – | no | excluded | GPL-3.0 | – |

Rules enforced by code and tests (`backend/tests/test_kinvox_ml.py`):
- a clip is used only if its generator's split equals the split of the speaker it imitates; a
  TRAIN generator's clone of a CALIB or FINAL speaker is dropped;
- FINAL families share no architecture family and no vocoder family with TRAIN or CALIB;
- FINAL generators cannot be run by the development corpus builder at all;
- no model is trained on non-commercial audio that it would then ship with: YourTTS output is
  training data for a detector (the detector does not reproduce it), Pocket TTS output is
  evaluation-only.

### As generated (Phase 5)

| Split | Bona fide | Spoof by generator |
|---|---|---|
| TRAIN | 975 clips (VCTK56 train speakers, LibriSpeech) | Piper 250, Soft-VC 160, YourTTS 180, FreeVC 180, plus Phase 3/4 VITS, YourTTS, FreeVC and Tortoise clips of TRAIN speakers |
| CALIB | 509 clips | kNN-VC 302, Kokoro 165, Kitten 120 |
| FINAL (after the freeze) | 960 trial clips (30 speakers x utterances 8-39) | ZipVoice 360, Pocket TTS 360, Matcha 60, Supertonic 60; seen controls on FINAL speakers: kNN-VC 180, YourTTS 180 |

Manifest `p5_data/manifest_v1.jsonl` (sha256 `6400310b…`, 5,121 development clips); the FINAL
records are built by `kinvox_ml/evaluation/final_eval.py:final_records()` only after the freeze.

**Licence caution (owner decision before any commercial release).** The YourTTS checkpoint is
CC BY-NC-ND 4.0, and its output was used as TRAIN data for the Kinvox-CM detectors. Whether a
detector trained on that output may be shipped commercially is not settled by the licence
text; if in doubt, retrain without the YourTTS clips (the training framework takes a filter:
`train_filter` in the run config). Pocket TTS output (non-commercial ONNX export) was used only
for the final evaluation and trained nothing. WavLM-Large is MIT; LibriSpeech and VCTK are
CC BY 4.0.

## Channel augmentation (not replay)

15 simulated operations (`kinvox_ml/augment.py`): telephone, cellular (8 kHz + Opus 6-8 kbps),
Opus 8-32 kbps, MP3 16-64 kbps, AAC 24-64 kbps (ffmpeg), resampling round trips, packet loss,
clipping, gain, MS-SNSD / coloured noise at 5-25 dB, pyroomacoustics RIRs (RT60 0.15-0.8 s),
speakerphone response, microphone EQ, spectral-gating denoise, dynamic-range compression.
Training uses up to three per window in random but deterministic chains; evaluation uses fixed
named conditions (clean, telephone, Opus 12k, AAC 32k, MP3 32k, noise 20 dB, noise 10 dB).
Physical replay (loudspeaker to air to microphone) is a separate category with no data yet.
