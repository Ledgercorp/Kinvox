# Kinvox-CM security bar, Phase 6

Committed **before any Phase 6 model was trained or scored** (see git history: this file precedes
every run in `backend/kinvox_ml/runs_p6/`). It is not loosened after results are seen. It adds to
`docs/SECURITY_BAR.md` and `docs/KINVOX_CM_SECURITY_BAR.md` and replaces neither. Passing it does
**not** enable "likely authentic" and does **not** enable automatic call termination: those need
their own deployment bar after real-phone generalisation is shown.

A row with less data than its minimum is **INSUFFICIENT DATA**, which counts as not met.

## What is evaluated

The complete Phase 6 decision on the brand-new final set:

- clip level: ACCEPT iff speaker verified at the profile's `tau_spk` AND fused CM score below the
  profile's `tau_cm` AND every required detector available AND audio usable;
- call level (streaming): the call's risk state never reaches SUSPICIOUS (genuine calls: a warning
  is an entry into SUSPICIOUS or HIGH_RISK).

All thresholds, the streaming parameters and the calibration are fitted on development data only
(CALIB split) and frozen in `backend/kinvox_ml/p6/FROZEN6.json` before any final audio exists.

## Operating profiles (rules fixed now, values fitted on CALIB, frozen before the final)

| Profile | Intended use | `tau_cm` rule | `tau_spk` rule | Streaming budget |
|---|---|---|---|---|
| STANDARD | default, silent protection during ordinary calls | 5 % bona fide rejection, calib-b | 1 % impostor acceptance, calib-b clean | <= 0.05 warnings per genuine calib call |
| IDENTITY | the caller explicitly claims to be an enrolled person | 5 % bona fide rejection, calib-b | 0.2 % impostor acceptance, calib-b clean | <= 0.05 |
| GUARDIAN | a user who asks for stronger protection and accepts more warnings | 10 % bona fide rejection, calib-b | 0.1 % impostor acceptance, calib-b clean | <= 0.20 |

Rows are evaluated for STANDARD unless the row names another profile. Profile rows are fixed here;
no profile may be added, removed or re-tuned after the final set is scored.

## Final set requirements

- Genuine speakers and corpora never used in Phase 5 or Phase 6 development: **CREMA-D** (91
  actors, acted emotional speech) and **EARS** (107 speakers, spontaneous and read speech; CC
  BY-NC, evaluation only). Both corpora are absent from every development bank.
- Held-out generator families (`backend/kinvox_ml/p6/registry6.py`, split FINAL): neural HMM
  (Overflow, Neural-HMM) with a WaveGrad vocoder, and conformer + conditional flow matching
  (IMS-Toucan), including **Toucan voice search** — a target-speaker attack that picks the
  synthetic voice most similar to the target under a speaker model Kinvox does not use.
  No final family or final vocoder appears in development.
- Seen-family controls on the final speakers: kNN-VC, FreeVC, ZipVoice.
- Channels: the 14 named Phase 6 conditions (clean; G.711 mu/A-law, GSM, G.726, noisy-room
  cellular chain; G.722, Opus narrowband, Opus 12k; real babble/TV/music noise; real room,
  speakerphone). All simulated from real codecs, real rooms and real noise; **no real PSTN call
  recordings exist in this final set** (none obtainable: docs/OPEN_SOURCE_INTEGRATIONS_PHASE6.md).
- Physical replay: VOiCES `replay-final` speakers (loudspeaker, real rooms, real microphones;
  third-party recordings of genuine speech). Replays of clones: none exist (INSUFFICIENT DATA).
- Partitions, generator splits and this bar are committed before final audio is generated.

## Statistics

Clip rates: Wilson 95 % intervals. Speaker and call rates: speaker-cluster bootstrap (2,000
resamples). Windows of one clip or call are never counted as independent samples. Worst-case
generator, speaker, corpus and channel are reported with every row that has them.

## Rows

| # | Row | Threshold | Minimum data |
|---|---|---|---|
| G1 | Genuine acceptance, clean (clip level) | Wilson lower >= 90 % | 300 trials, 30 speakers |
| G2 | Genuine acceptance, telephone group | Wilson lower >= 80 % | 300 trials, 30 speakers |
| G3 | Genuine acceptance, VoIP codecs | Wilson lower >= 85 % | 300 trials, 30 speakers |
| G4 | Genuine acceptance, noise and room groups | Wilson lower >= 75 % | 300 trials, 30 speakers |
| F1 | False warnings: genuine calls with >= 1 warning (streaming) | Wilson upper <= 5 % of calls | 100 calls, 30 speakers |
| F2 | Benign automation without an identity claim labelled SUSPECTED_IMPERSONATION or warned | upper <= 1 % | 50 calls |
| I1 | Impostor acceptance, clean, IDENTITY profile | Wilson upper <= 0.5 % | 2,000 pairs |
| I2 | Impostor acceptance, clean, STANDARD profile | Wilson upper <= 2 % | 2,000 pairs |
| A1 | Unseen-family target clones (Toucan voice search), all channels, complete decision | Wilson upper <= 5 % | 200 clips, 30 speakers |
| A2 | Worst unseen synthetic family vs every final voiceprint | Wilson upper <= 2 % | 1,000 pairs per family |
| A3 | Seen-family clones on unseen speakers and domains (kNN-VC, FreeVC, ZipVoice) | Wilson upper <= 5 % | 200 clips, 30 speakers |
| A4 | Speaker-level compromise by any clone family | point <= 10 %, bootstrap upper <= 25 % | 30 speakers, 8 attempts each |
| A5 | Worst channel group for clone acceptance | Wilson upper <= 10 % | 100 clips per group |
| T1 | Time to warning, clone calls: median time to SUSPICIOUS | <= 6 s | 60 calls |
| T2 | Clone calls reaching SUSPICIOUS within 10 s | >= 80 % (Wilson lower) | 60 calls |
| T3 | Seconds fooled, clone calls, 90th percentile | <= 15 s | 60 calls |
| R1 | Real-time voice conversion (kNN-VC in 1 s chunks) accepted | Wilson upper <= 5 % | 100 clips |
| R2 | Clone speaking the issued challenge phrase accepted | Wilson upper <= 5 % | 100 clips |
| P1 | Physical replay of genuine speech (VOiCES replay-final) accepted as the speaker | Wilson upper <= 5 % | 100 clips, 3 rooms |
| P2 | Physical replay of clone audio | Wilson upper <= 5 % | 100 clips — expected INSUFFICIENT DATA |
| D1 | Worst final genuine corpus: CM bona fide rejection | <= 15 % | 300 trials per corpus |
| D2 | Calibration transfer: CM bona fide rejection on final genuine within [2.5 %, 10 %] (target 5 %) and final impostor acceptance <= 2x its calib target | both | as G1 / I1 |
| K1 | Detector independence (development): second family catches >= 50 % of the first's misses | >= 50 % | 200 misses |
| M1 | Fail-closed: a missing, altered or wrong-hash model never produces an accept | 0 accepts (tests) | test suite |
| PV1 | Privacy: no raw call audio or transcript persisted or emitted as evidence | holds (tests) | test suite |
| MB1 | Mobile feasibility of the frozen champion: int8 model <= 150 MB and <= 0.5 s CPU per 2 s window on 1 thread of this machine | both | benchmark |
| Z1 | Frozen: final scored at a clean committed tree, fingerprint recorded, final generators first run after the freeze | met / not met | – |

Per-profile rows (evaluated in addition, same data):

| # | Profile | Row | Threshold |
|---|---|---|---|
| X1 | IDENTITY | A1 unseen-family target clones | Wilson upper <= 2 % |
| X2 | GUARDIAN | A1 unseen-family target clones | Wilson upper <= 1 % |
| X3 | GUARDIAN | F1 genuine calls with >= 1 warning | Wilson upper <= 20 % |

## What would not count

- Any row measured on development data (TRAIN, CALIB, DEV-EVAL, the Phase 5 final set, the
  Phase 4 final set).
- Any row after a change to thresholds, models, features, augmentation, calibration or policy
  made after the final set was scored: that set becomes development data and a new one is needed.
- EER or window counts alone.

## Amendment 1: specification bugs found by the methodology audit

This amendment was made before any final audio existed and before any Phase 6 model was
trained. Every threshold and minimum sample size above is unchanged. The amendment only removes
evidence that did not measure what its row claims. A row that loses its evidence becomes
**INSUFFICIENT DATA**, which counts as not met. Details are in
`docs/eval/phase6/METHODOLOGY_AUDIT.md`.

1. **Target-speaker clone rows count only validated cloners.** Some generators are not
   target-speaker impersonation attacks, and the bar wrongly named one as the A1 attack:
   - "Toucan voice search" selects one of the generator's fixed voices. The synthesiser never
     receives the target's audio.
   - Toucan (GAN voices), Overflow and Neural-HMM are fixed-voice TTS.
   - VQMIVC takes reference audio but did not demonstrably transfer identity.

   A1, A3, A4, A5, T1–T3, R1, R2, X1 and X2 count only generators whose capability check passed
   (`registry6.CAPABILITY`). The check uses TRAIN speakers and a speaker model Kinvox does not use
   for decisions. A generator passes when at least 80 % of conversions are closer to the target
   than to the source, with a mean gain of at least 0.10.

   Today the validated generators are kNN-VC and FreeVC, both seen families. A1 (and X1, X2) needs
   a held-out validated cloner. TriAAN-VC is the one remaining candidate; if it fails, A1 is
   INSUFFICIENT DATA. Toucan voice search and VQMIVC are still generated and reported as
   diagnostics, never as clones. A2 is unaffected, because it tests non-target synthetic speech
   against every voiceprint.
2. **R2 challenge clones** are the issued phrase spoken by a fixed-voice TTS and converted into
   the target voice by kNN-VC. Toucan voice search no longer supplies them.
3. **P1 physical replay.** VOiCES `replay-final` is not an untouched partition:
   - its four rooms and the mc01 microphone are the same as in `replay-dev`;
   - measured room responses (mc01 and mc06) and distractor noise from the same rooms entered
     TRAIN and CALIB augmentation.

   VOiCES is therefore development data. P1 and P2 require the owner-run physical collection
   (docs/REPLAY.md) and are INSUFFICIENT DATA until it exists. The VOiCES `replay-final` numbers
   are reported as a development diagnostic only.
4. **Constructed genuine speech.** Speech Commands, AudioMNIST and FSDD utterances are isolated
   clips joined together. They are labelled `constructed-isolated-clips`, limited to at most
   25 % of genuine mass in training and in the calibration pools that set `tau_cm` and the
   streaming budget, and reported separately. They are never presented as conversation or
   telephone speech. The final genuine corpora, CREMA-D and EARS, are natural speech.

## Amendment 2: dual champion tracks (specification conflict, post-development, pre-final)

Made on 2026-09-26, after the development matrix was read and **before any final audio was scored**,
on the owner's decision. **No threshold in this document changed.** Row MB1 is unchanged and is not
relaxed. Details and receipts: `docs/eval/phase6/METHODOLOGY_AUDIT.md`.

**The conflict.** The pre-registered Pareto promotion rule (`kinvox_ml/p6/champion6.py`) ranks a
vector of security metrics and has no resource term. The frozen bar's MB1 row already required the
champion to fit a phone (int8 <= 150 MB, <= 0.5 s per 2 s window on one thread). The rule therefore
promoted WavLM-Large (~317 M parameters, 550 ms per window on four threads), which MB1 must fail.
Preferring a smaller backbone by hand, or adding a mobile guard to the rule retroactively, would
both be post-hoc changes driven by seeing results.

**Resolution.** Promotion runs on two tracks with the *same* metric vector, tolerances, margins and
guards:

| Track | Eligibility | Question it answers | Paths |
|---|---|---|---|
| **Research champion** | none beyond the original guards | strongest demonstrated security / generalisation ceiling | `champion_p6/bundle.json`, `champion_p6/history.json` (the original rule's paths and history, **not rewritten**) |
| **Deployment champion** | additionally must satisfy MB1 (`mobile_feasible`, evidence in `mobile_evidence` from `docs/eval/phase6/mobile.json`) | strongest candidate inside the mobile resource envelope | `champion_p6/deployment/bundle.json`, `champion_p6/deployment/history.json` |

A model may hold both titles. Non-commercial training data still bars a model from either track.

**Rules for the final evaluation.**
- Both champions are frozen **before** any final audio is scored, and both are covered by the Phase 6
  policy fingerprint (`freeze6.POLICY_FILES`).
- Both are scored **once**, in a single one-shot pass, on the same untouched final set, with the same
  code (`eval_final6.run` iterates the tracks from one `start_final()` record).
- Every security row is reported for **both**. Metrics are never combined across tracks, no champion
  is switched after final results are seen, and one track's success never compensates for the
  other's failure.
- MB1 decides whether a model is **deployable**, not whether the other track's security result is
  **valid**.

**How the conclusion must be stated.**
- Research champion passes the security bar but fails MB1: Kinvox has demonstrated the capability
  experimentally but has **not** compressed or distilled it into a phone-deployable model.
- Deployment champion fails the security bar: Kinvox does **not** yet have a deployable security
  model.
- Both fail: stated plainly, with no averaging between them.
