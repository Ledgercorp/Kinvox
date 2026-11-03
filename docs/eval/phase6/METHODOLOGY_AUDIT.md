# Phase 6 methodology audit (before the experiment matrix, before any final audio)

This audit was requested after the Phase 6 partitions and security bar were committed, but before:
- any Phase 6 head was trained;
- any final audio was generated;
- any final speaker, corpus or generator was scored.

It covers three points:
1. Are the held-out attacks real target-speaker impersonation attacks?
2. Is constructed genuine speech acting as a shortcut?
3. Is the final physical-replay evidence untouched?

The resulting specification fixes are in *Amendment 1* of `docs/KINVOX_CM_SECURITY_BAR_PHASE6.md`.
They only remove evidence; no threshold was loosened.

## 1. Held-out attack generators: can each one impersonate a *target* speaker?

**Criterion.** A generator counts as a target-speaker attack only if it meets both conditions:
- it accepts reference audio of the target and produces new content in the target's voice;
- a capability check shows that it works.

**Capability check.**
- Speakers are TRAIN speakers only.
- Audio stays in memory and is never scored by a countermeasure.
- Similarity is measured with Resemblyzer (not a Kinvox decision model), against a held-out
  utterance of the target.
- A generator passes when at least 80 % of conversions are closer to the target than to the
  source, and the mean gain over the source–target similarity is at least 0.10.
- kNN-VC is the positive control. 3D-Speaker CAM++ gives a second opinion.

Evidence: `docs/eval/phase6/generator_capability.json`.

| Generator | Split | Takes target audio? | Check | Classification | Counts toward clone rows |
|---|---|---|---|---|---|
| Overflow (LJSpeech) + WaveGrad | FINAL | no: single-speaker model | n/a | fixed-voice TTS (synthetic / automation) | no (A2, F2 only) |
| Neural-HMM (LJSpeech) + WaveGrad | FINAL | no | n/a | fixed-voice TTS | no |
| IMS-Toucan v3.0, GAN voices | FINAL | no: cloning needs SpeechBrain ECAPA (Hugging Face only, unreachable) | n/a | fixed-voice TTS | no |
| Toucan voice search | FINAL | no: picks one of 240 fixed GAN voices with a Resemblyzer oracle | n/a | lookalike diagnostic | no |
| VQMIVC (VQ-CPC + MI disentanglement, ParallelWaveGAN) | FINAL | yes | Resemblyzer 5/8, gain 0.07; CAM++ 0/8 | reference conversion, identity transfer **not demonstrated** | no (diagnostic) |
| TriAAN-VC (triple adaptive attention, CPC, ParallelWaveGAN) | FINAL | yes | Resemblyzer 8/8, gain 0.2362; CAM++ 1/8, gain 0.0977 | **validated** held-out cloner | yes (A1, X1, X2) |
| kNN-VC | seen control | yes | Resemblyzer 8/8, gain 0.24 | **validated** | yes (A3, R1, R2, A4/A5/T) |
| FreeVC | seen control | yes | natural references 22/25, gain 0.24; constructed references 15/24, gain 0.06 | **validated** (natural references) | yes (A3, A4/A5/T) |
| ZipVoice | development (Phase 5 FINAL) | yes | not downloaded (disk) | seen-family regression control | would count in A3 |

**Consequence (updated after the TriAAN-VC check).** TriAAN-VC passed, so Phase 6 has one
validated held-out target-speaker cloning family for A1, X1 and X2 (a single family: the report
says so). Before that check no held-out family qualified. The Phase 6 final set would then measure
unseen **speakers, corpora and channels** against *seen* cloning families, plus unseen *synthetic*
families that are not clones. It would not measure unseen **cloning** families. The final report
will state this plainly.

A further finding: 69 of the 94 development FreeVC clips target constructed-corpus speakers,
whose references are too short and too unnatural for the conversion to transfer identity. They
are synthetic speech, but weak clones.

### Open-source search for a held-out cloner (receipts, 2026-09-25, from this container)

| Candidate | Weights hosted at | Reachable | Licence | Result |
|---|---|---|---|---|
| OpenVoice v1/v2 (Coqui zoo entries) | huggingface.co / myshell S3 | no (000 / 403) | MIT | CKPT-UNAVAILABLE |
| XTTS v1/v2, Bark (Coqui zoo) | huggingface.co | no | CPML / MIT | CKPT-UNAVAILABLE |
| YourTTS | GitHub (Coqui) | yes | CC BY-NC-ND | already development (research track) |
| Tortoise | GitHub | yes | Apache-2.0 | already TRAIN |
| sherpa-onnx cloners (ZipVoice, Pocket) | GitHub releases | yes | Apache / CC BY-NC | already development |
| F5, CosyVoice, Seed-VC, GPT-SoVITS, StyleTTS2, Chatterbox, Fish, VoiceCraft, SV2TTS, LLVC | Hugging Face / ModelScope | no | various | CKPT-UNAVAILABLE |
| VQMIVC | GitHub release v0.0 | **yes** | MIT | integrated; capability not demonstrated |
| TriAAN-VC | GitHub release v1.0 (cpc.pt, model-cpc-split.pth 798 MB, vocoder.pkl) | **yes** | MIT | candidate, check pending |
| FragmentVC, S2VC | GitHub releases (model) + fairseq wav2vec_small.pt (dl.fbaipublicfiles; torchaudio mirror on download.pytorch.org) | dependency no (000 / proxy 403) | MIT | dependency CKPT-UNAVAILABLE |
| QuickVC, DDDM-VC, control-vc, AGAIN-VC, VQMIVC (Drive copy) | Google Drive | no | MIT | CKPT-UNAVAILABLE |
| NeuralVC | OneDrive | not attempted: login-gated share | MIT | CKPT-UNAVAILABLE |
| AdaIN-VC | speech.ee.ntu.edu.tw | no (403) | Apache-2.0 | CKPT-UNAVAILABLE |
| LinearVC, Phoneme Hallucinator | GitHub (build on the kNN-VC WavLM + HiFi-GAN) | yes | MIT | same family as kNN-VC: not held out |

Hosts that fail from this container: Hugging Face (and hf-mirror), ModelScope, Google Drive,
Zenodo, Edinburgh DataShare, OpenSLR, NGC, Kaggle, dl.fbaipublicfiles and download.pytorch.org.
The GitHub API and release listing pages return 403; direct release-asset downloads, raw GitHub
and PyPI work. No paid option was used.

## 2. Constructed genuine speech (shortcut risk)

Speech Commands, AudioMNIST and FSDD "utterances" are isolated one-word or one-digit clips joined
together. They are challenge-domain speech, not conversation.

Composition before the fix, TRAIN bank, clean bona fide windows:
- constructed: 1,219 (Speech Commands 600, AudioMNIST 379, FSDD 240), which is **60 %**;
- natural: 809 (VCTK 558, LibriSpeech 251).

Corpus-balanced sampling made this worse (three of five corpora are constructed). The CALIB
bank's bona fide pool was 55 % constructed, and that pool set `tau_cm`.

**Fixes** (`registry6.CONSTRUCTED_CORPORA`, `heads.cap_constructed` / `balanced_weights`,
`eval6`, `pipeline6`):
- label `construction = constructed-isolated-clips | natural-utterance`, derived from the corpus;
- training: constructed bona fide rows are dropped deterministically to at most 25 % of bona fide
  rows;
- balanced modes: sampling mass is natural 75 % / constructed 25 % within the bona fide half;
- `tau_cm` is fitted on a calib-b bona fide pool with at most 25 % constructed;
- the streaming false-warning budget is fitted on natural genuine calls only;
- constructed calls are reported separately, never as conversation or telephone calls;
- every development run reports:
  - `bonafide_rejection_by_construction`;
  - a **construction probe**: 5-fold logistic regression separating constructed from natural
    bona fide, on the head embedding and on the frozen backbone;
  - a construction silhouette.

Corpus labels are kept, and the corpus probe is unchanged.

Results: filled in by the experiment matrix (`docs/eval/phase6/dev_matrix.json`) and summarised
in `docs/EVALUATION_PHASE6.md`.

## 3. Physical replay validity (VOiCES)

Inventory, verified from `p6_data/genuine.jsonl` and the bank indexes:

| | replay-dev | replay-final |
|---|---|---|
| speakers | 168 | 132 (disjoint by hash) |
| rooms | rm1–rm4 | rm1–rm4 (**same**) |
| capture mic of the replays | mc01 studio-close | mc01 studio-close (**same**) |
| replays / clean sources | 1,344 / 336 | 1,056 / 264 |

Other VOiCES material in development augmentation:
- **Room responses:** the measured impulse responses of rm1–rm4 (mc01 and mc06) are the
  `room_real` condition in TRAIN (539 windows) and CALIB (629 windows).
- **Noise:** real distractor recordings (babble, music, TV) from the same rooms are the
  `noise_real` condition in TRAIN (573 windows).

The `replay-dev` bank is a development diagnostic. The replay-final file list hash (1,320 files)
is `7be859cc12eee3fcba212ef5a149b570c8f0a60b98207b2ee8364fff98674108`.

**Verdict.** The replay-final speakers are untouched, but its rooms, microphone, loudspeaker chain
and room acoustics all entered development. It is not a fully untouched replay partition.
**VOiCES is development data** and cannot count as Phase 6 final physical-replay evidence. P1 and
P2 are INSUFFICIENT DATA until an owner-run collection exists (docs/REPLAY.md protocol: new rooms,
new devices, consenting speakers, and a partition committed before recording). Digital room or
codec augmentation is never substituted for physical replay.

Other physical-replay corpora searched:

| Corpus | Physical? | Hosting | Reachable | Licence |
|---|---|---|---|---|
| ReplayDF (2025, replayed deepfakes, 109 setups) | yes | Hugging Face datasets | no | non-commercial research |
| EchoFake (2025) | yes | Hugging Face | no | research |
| ASVspoof 2017 v2 (RedDots Replayed) | yes | Edinburgh DataShare | no | ODC-By |
| ASVspoof 2021 PA eval | yes | Zenodo | no | ODC-By |
| ReMASC, VSDC, AVspoof / BTAS 2016, LRPD | yes | request forms / EULA | not obtainable without owner action | research EULAs |
| ASVspoof 2019 PA | **simulated** | — | — | excluded by rule |

## ZipVoice

ZipVoice was Phase 5's strongest known failure, so it is a valuable regression control. Its
weights were deleted for disk space and it is not in the Phase 6 final set. If storage allows it
will be restored as a seen-family control (A3). If it stays out, **the Phase 6 final report loses
the direct Phase 5 → Phase 6 regression comparison on that family**, and says so. Its absence
does not block Phase 6.

## 4. Specification conflict: promotion rule vs the MB1 mobile row (dual champion tracks)

Found after the development matrix was read, resolved before any final audio was scored. Bar
*Amendment 2* has the normative wording; this section records the evidence.

The pre-registered Pareto rule has no resource term, so it promoted the best generaliser:

| candidate | unseen-family acceptance | worst-corpus rejection | telephone rejection | dependence vs random | latency (4 threads) | MB1 |
|---|---|---|---|---|---|---|
| wavlm-groupdro-commercial | **0.302** | 0.148 | 0.018 | 0.94 | 550 ms | **fails** (~317 M params; 150 MB int8 / 0.5 s 1-thread budget) |
| whisper-matched_proj_dann-commercial | 0.588 | 0.137 | — | 1.07 | 110 ms | expected to pass (measured in `mobile.json`) |

The WavLM result is not a corpus shortcut: after INLP removes linear corpus identity its spoof EER
moves 0.158 -> 0.149, i.e. *better* than nulling the same number of random directions (ratio 0.94).
Corpus identity is nevertheless still highly recoverable from its representation (natural-corpora
probe: 0.996 balanced accuracy at the raw backbone, 0.865 at the embedding), so the owner's rule
"do not promote merely because its spoof EER is lower" was checked on the dependence test rather
than on the probe alone.

Resolution: two tracks, same metrics and guards, the deployment track additionally gated on MB1.
The original rule, its bundle path and its history are untouched. Both champions are frozen before
final scoring and evaluated once on the same final set, reported separately and never combined.
