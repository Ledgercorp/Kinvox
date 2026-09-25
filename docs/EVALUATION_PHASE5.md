# Phase 5 evaluation: Kinvox-CM

Kinvox-CM is the open, locally trained countermeasure built in Phase 5 (architecture:
docs/KINVOX_CM.md; bar: docs/KINVOX_CM_SECURITY_BAR.md, committed before any detector was
trained). This document has two parts that must not be confused:

- **Development results** (TRAIN and CALIB data; every number below this line until "Final
  evaluation"). Model selection, fusion and thresholds were made on these. They are not
  evidence of security.
- **Final evaluation** on unseen speakers and unseen generator families, scored once, after the
  freeze. Only this part is measured against the bar.

The Phase 4 final corpus (Tortoise, FreeVC, YourTTS on the Phase 4 final speakers) is
development data from Phase 5 on and is used here only as TRAIN material. It is not described
anywhere as untouched final data.

## Data actually used

| | TRAIN | CALIB | FINAL |
|---|---|---|---|
| Speakers | 18 VCTK56 + 170 LibriSpeech | 10 VCTK56 + 91 LibriSpeech | 30 VCTK56, never used before |
| Generator families | VITS (YourTTS, VCTK-VITS, LJ-VITS, Piper), SSL-bottleneck VC (FreeVC), HuBERT-soft VC (Soft-VC), AR+diffusion (Tortoise) | retrieval VC (kNN-VC), StyleTTS2 (Kokoro), Kitten | flow matching (ZipVoice, Matcha, Supertonic), continuous-latent AR LM (Pocket TTS) + seen controls (YourTTS, kNN-VC) on final speakers |
| Clips | 975 bona fide, 1,856 spoof | 509 bona fide, 581 spoof | generated after the freeze |
| Windows | 10,983 (3 variants: clean + 2 random chains) | 10,773 (7 named conditions) | – |

Sub-splits are speaker-disjoint: train-fit trains weights, train-val stops training and fits
the SASV learners, calib-b fits fusion and both thresholds, calib-a reports. Calib-a holds 3,416
clip-condition trials (1,778 spoof, 1,638 bona fide) from 10 VCTK and ~45 LibriSpeech speakers.

## Detectors (calib-a, clip level, thresholds from calib-b at 5 % bona fide rejection)

| Detector | Representation | Params | EER | kNN-VC accepted | Kokoro accepted | Kitten accepted | Train time (4-core CPU) |
|---|---|---|---|---|---|---|---|
| **SSL head** | frozen WavLM-Large, 13 layers mean+std, learned layer weights + MLP | 0.53 M (+316 M frozen) | **5.9 %** | 56 / 1,043 | 1 / 420 | 0 / 315 | 56 s (features: ~2 h per bank) |
| RawResNet | learned stride-16 conv front end, SE-ResNet | 0.33 M | 27.5 % | 730 / 1,043 | 238 / 420 | 244 / 315 | 16 min |
| LCNN | own LFCC + max-feature-map CNN | 0.20 M | 31.7 % | 71 % | 86 % | 53 % | 28 min |
| AASIST (Phase 2-4 baseline) | sinc filterbank, graph attention (ASVspoof 2019 LA) | 0.30 M | 23.9 % | 62 % | 33 % | 60 % | – (pretrained) |

All three CALIB families are unseen by every Kinvox-CM detector. The SSL head generalises to
them; the two small models trained from scratch on ~9,400 windows do not. Both stopped at
their first epoch (train-val loss noisy on ~1,600 windows): a capacity and data problem, not a
tuning one, see "Challengers".

Per channel group, SSL head (EER / bona fide rejected / spoof accepted at the operating point):
clean 3.1 / 3.8 / 3.1 %, telephone 5.5 / 7.7 / 3.5 %, codecs 4.7 / 9.1 / 2.9 %, noise
9.6 / 16.9 / 3.5 %. Noise is its weakest condition.

## Detector independence (calib-a, thresholds from calib-b)

| Pair | Spoofs missed by A | by B | by both | B catches A's misses | A catches B's misses | spoof score Spearman |
|---|---|---|---|---|---|---|
| LCNN / RawResNet | 1,266 | 1,212 | 829 | 34.5 % | 31.6 % | −0.06 |
| LCNN / SSL head | 1,266 | 57 | 41 | 96.8 % | 28.1 % | 0.23 |
| RawResNet / SSL head | 1,212 | 57 | 44 | 96.4 % | 22.8 % | −0.04 |
| AASIST / SSL head | 981 | 57 | 46 | 95.3 % | 19.3 % | 0.07 |
| AASIST / RawResNet | 981 | 1,212 | 700 | 28.6 % | 42.2 % | 0.19 |

The detectors do make different errors (low score correlation), but the weak detectors catch
only a quarter of what the SSL head misses, at the cost of their own false alarms. Row K13 of
the bar (second-strongest family catching >= 50 % of the strongest's misses, >= 200 misses) is
**INSUFFICIENT DATA** on development data: the SSL head misses only 57 spoofs, and the
second-strongest family catches 22.8 % of them.

## Fusion (monotonic, missing-aware LR fitted on calib-b)

| Fusion set | EER calib-a | Worst CALIB family accepted | Weights (standardised) |
|---|---|---|---|
| SSL head only | 5.9 % | 5.4 % | ssl 2.70 |
| **SSL head + RawResNet (champion)** | 6.1 % | **4.3 %** | ssl 2.53, raw 0.68 |
| SSL head + RawResNet + LCNN | 6.35 % | 5.4 % | ssl 2.45, raw 0.64, lcnn 0.46 |

Adding a weak detector costs a little EER but lowers acceptance at the fixed operating point,
which is what the product uses. Nothing is averaged: every weight is fitted, non-negative and
printed.

## Complete decision (TitaNet speaker check AND fused CM), calib-a

Operating points from calib-b: speaker 0.5 % impostor acceptance (clean, 4,467 pairs), CM 5 %
bona fide rejection (all conditions). Champion bundle `b443d1b5652a`.

| | Result |
|---|---|
| Genuine accepted, clean | 164 / 169 = 97.0 % |
| Genuine accepted, telephone | 124 / 169 = 73.4 % |
| Genuine accepted, codecs | 486 / 507 = 95.9 % |
| Genuine accepted, noise | 316 / 338 = 93.5 % |
| Impostor accepted, clean | 44 / 4,473 = 0.98 % (95 % CI 0.73–1.32 %) |
| kNN-VC target clones accepted (all channels) | 25 / 469 = 5.3 % (CI 3.6–7.8 %) |
| Speakers defeated at least once by kNN-VC | 4 of 10 (bootstrap 10–70 %) |
| Speaker check alone, kNN-VC clones passing | 88.7 % |

Two things stand out. First, the speaker threshold set at 0.5 % on calib-b gives 0.98 % on
calib-a: raw TitaNet cosine does not hold its impostor rate across speaker sets. Second,
telephone audio costs a quarter of genuine callers, mostly in the speaker check.

## SASV: cascade vs learned joint scores (calib-a, 90 % clean genuine acceptance)

| System | Impostors accepted | kNN-VC clones accepted |
|---|---|---|
| TitaNet alone | 0 / 4,473 | 139 / 469 = 29.6 % |
| Cascade as one score (min of standardised margins) | 0 / 4,473 | 5 / 469 = 1.1 % |
| Score-level SASV (monotonic LR on TitaNet cosine + CM logits, fitted on train-val) | 0 / 4,473 | 0 / 469 |
| Embedding-level SASV (MLP on TitaNet pair features + PCA of SSL statistics) | 3 / 4,473 | 47 / 469 = 10.0 % |

At the stricter 90 % point the score-level combination stops every kNN-VC clone on calib-a and
the cascade stops all but 1.1 %, while the speaker model alone passes 30 %. The frozen product decision is the cascade
at the bar's operating points (97 % clean genuine acceptance), where 5.3 % get through: the
difference is mostly the operating point, not the combiner. The embedding-level learner
overfits the few train-val speakers and is worse than the simple score-level combination.

## TitaNet calibration and AS-norm (development only; production policy unchanged)

| Speaker model | tau (calib-b) | Impostor calib-a | Genuine telephone | kNN-VC passing speaker check |
|---|---|---|---|---|
| TitaNet cosine | 0.453 | 1.01 % | 75.7 % | 88.7 % |
| TitaNet + AS-norm (cohort: 44 TRAIN speakers, top-20) | 2.642 | **0.40 %** | **98.8 %** | 97.4 % |
| Resemblyzer | 0.768 | 1.18 % | 1.2 % | 74.8 % |

AS-norm makes the threshold transfer to new speakers and recovers telephone callers, but it
also accepts more clones before the CM sees them. In the complete decision it raised kNN-VC
acceptance from 5.3 % to 6.0 %, so it was **rejected** under the promotion rule fixed before
any model existed. The app's production speaker policy is unchanged.

## Champion / challenger history (kinvox_ml/champion/history.json)

| # | Challenger | Outcome | Reason |
|---|---|---|---|
| 1 | SSL+Raw+LCNN, TitaNet | promoted, then **voided** | the impostor guard was not applied to a first champion (code bug); fixed and voided in history, nothing deleted |
| 2 | SSL+Raw+LCNN, TitaNet (all-pairs impostor measurement) | rejected | impostor 1.006 % > 1 % guard |
| 3 | **SSL+Raw, TitaNet** | **champion** | first bundle passing every guard |
| 4 | SSL only | rejected | kNN-VC 5.3 → 7.9 %, noise genuine −6 pt |
| 5–6 | AS-norm with SSL+Raw / SSL+Raw+LCNN | rejected | kNN-VC +0.5–0.7 pt |
| 7–9 | SSL head seeds 21, 31, hard-negative (+Raw) | rejected | 5.3 → 5.1–5.3 %: within seed variance |
| 10 | five-detector ensemble | rejected | impostor guard |
| 11 | RawResNet, lower learning rate (+SSL) | rejected | kNN-VC 5.3 → 7.5 % (overfits TRAIN families) |
| 12 | SSL+Raw+AASIST | rejected | kNN-VC 5.3 → 7.7 %, 6 of 10 speakers defeated |

AASIST is the one detector with fully independent lineage (other representation, other
training data), and it still catches only 19 % of the SSL head's misses. With TitaNet alone in
front of it (the Phase 4-style decision) 70.6 % of kNN-VC clones pass and all 10 calibration
speakers are defeated; the Kinvox-CM champion brings that to 5.3 % and 4 of 10.

Seed variance of the SSL head (calib EER over all windows): 6.8–7.4 %. The hard-negative run
(20 % hardest train-fit windows, 30 % of each epoch, mined from train-fit only) reached 6.7 %:
indistinguishable from seed noise.

## Generation cost of the attacks (development generators, shared 4-core CPU)

| Generator | Median seconds per clip | Median clip length | Real-time factor |
|---|---|---|---|
| Piper (VITS) | 0.24 | 3.7 s | 0.06 |
| kNN-VC (any-to-any VC) | 3.1 | 8.0 s | **0.40** |
| Kitten | 2.6 | 4.8 s | 0.54 |
| Kokoro | 2.8 | 3.6 s | 0.86 |
| Soft-VC | 6.6 | 5.0 s | 1.31 |
| YourTTS | 8.2 | 5.2 s | 1.34 |
| FreeVC | 22.6 | 5.1 s | 4.62 |

Measured while other jobs shared the CPU, so these are upper bounds. kNN-VC converts faster
than real time on two CPU threads: a live voice-conversion call is practical without a GPU.
The challenge phrase does not stop it.

## Final evaluation (scored once, after the freeze)

**Kinvox-CM security bar: NOT MET.** Frozen fingerprint `3b63460954fda203…` (commit `eb8028a`,
bundle `b443d1b5652a`), frozen 10:46:30Z; the first final-generator audio was written at
10:47:21Z. 30 FINAL speakers never used before, 14,588 clip-condition trials, seven channel
conditions. Nothing was re-tuned after scoring. Full numbers: docs/eval/phase5/final.json.

| Row | Status | Result (95 % interval) | Threshold |
|---|---|---|---|
| K1 genuine, clean | MET | 906 / 908 = 99.8 % (99.2–99.9) | lower >= 85 % |
| K2 genuine, telephone | **NOT MET** | 544 / 908 = 59.9 % (56.7–63.1) | lower >= 70 % |
| K3 genuine, codecs | MET | 2,710 / 2,724 = 99.5 % | lower >= 70 % |
| K4 genuine, noise | MET | 1,777 / 1,816 = 97.9 % | lower >= 60 % |
| K5 impostor, clean | **NOT MET** | 399 / 26,332 = 1.52 % (1.37–1.67) | upper <= 0.5 % |
| K6 seen-generator clones | **NOT MET** | 186 / 2,359 = 7.9 %: kNN-VC 16.9 %, YourTTS 0 / 1,260 | upper <= 2 % |
| K7 unseen-generator clones | **NOT MET** | 526 / 5,033 = 10.5 % (9.6–11.3) | upper <= 5 % |
| K8 worst unseen family | **NOT MET** | flow matching (ZipVoice) 526 / 2,520 = 20.9 %; AR latent LM (Pocket) 0 / 2,513 | upper <= 10 % |
| K9 speaker-level compromise | **NOT MET** | **27 of 30 speakers** defeated at least once (bootstrap 77–100 %) | point <= 10 %, upper <= 25 % |
| K10 unseen clones per channel | **NOT MET** | telephone 8.2 %, codecs 10.9 %, noise 10.2 % | each upper <= 5 % |
| K11 unseen clone saying the challenge | MET | 50 / 1,673 = 3.0 % (2.3–3.9) | upper <= 5 % |
| K12 unseen non-cloning synthetic | MET | 0 / 25,200 pairs | upper <= 1 % |
| K13 detector independence | INSUFFICIENT DATA | SSL head missed 57 calib-a spoofs (< 200); RawResNet caught 22.8 % | >= 50 % |
| K14 frozen | MET | clean tree, fingerprint unchanged, final audio after the freeze | – |

Because K2, K5-K10 are not met (and the replay rows of docs/SECURITY_BAR.md remain
INSUFFICIENT DATA), nothing is enabled: the app's `likely_authentic` outcome stays off.

### Where it failed

| Final generator | Passes speaker check alone | CM accepts | Complete decision accepts |
|---|---|---|---|
| ZipVoice (flow matching, unseen) | 95.6 % | 21.5 % | 20.9 % |
| Pocket TTS (AR latent LM, unseen) | 4.1 % | 0.4 % | 0 % |
| kNN-VC (CALIB family, new speakers) | 85.1 % | 20.1 % | 16.9 % |
| YourTTS (TRAIN family, new speakers) | 78.7 % | 0 % | 0 % |
| Matcha, Supertonic (unseen, non-cloning) | – | 0 / 840 | 0 / 25,200 pairs |

- **ZipVoice is the attack that works**: a zero-shot flow-matching model with a Vocos vocoder,
  cloning from four reference utterances, sounds enough like the target to pass TitaNet 96 % of
  the time, and one clip in five also passes the CM, on every channel. It defeated 27 of 30
  speakers at least once. Pocket TTS, the other unseen family, mostly fails to sound like the
  target at all, so the speaker check stops it; averaging the two would hide this.
- **K11 is met for two reasons, neither of them strong.** Half of the challenge clips are
  Pocket TTS (0 / 833 accepted). ZipVoice challenge clips ("Sure. <phrase>. <phrase>.") pass
  50 / 840 = 6.0 %, against 476 / 1,680 = 28.3 % for its ordinary lines: the repeated, spelled-out
  format is harder for it. A ZipVoice-only challenge row would fail the 5 % limit.
- **The CM operating point did not transfer between corpora** (post-hoc diagnostic, nothing
  re-tuned): tau_cm was set at 5 % bona fide rejection on calib-b, where LibriSpeech bona fide
  scores much more "spoof-like" (median fused logit −0.62) than VCTK bona fide (−2.94). The final
  set is all VCTK, so bona fide rejection fell to 0.2-2 % and the threshold was loose for these
  speakers. kNN-VC clones of VCTK speakers also score lower than those of LibriSpeech speakers
  (+1.19 final, +1.70 calib VCTK, +2.12 calib all). The detector responds partly to the recording
  corpus, not only to synthesis.
- **The speaker threshold did not transfer either**: 0.5 % impostor acceptance on calib-b became
  1.0 % on calib-a and 1.5 % on the final speakers (predicted in development; AS-norm, which
  fixed it there, was rejected by the promotion rule because it admitted more clones).
- **Telephone audio**: 60 % of genuine telephone calls are accepted, mostly lost in the speaker
  check.

### Generation cost of the final attacks (shared 4-core CPU)

| Generator | Median s / clip | p90 |
|---|---|---|
| Matcha | 0.33 | 0.42 |
| Supertonic | 1.02 | 1.20 |
| kNN-VC | 1.43 | 2.79 |
| YourTTS | 1.51 | 2.35 |
| Pocket TTS | 2.06 | 2.88 |
| ZipVoice (4 flow steps, 4-utterance prompt) | 18.7 | 32.4 |

The strongest attack is also the slowest: ZipVoice needs ~19 s of CPU per 3-4 s clip here, so it
is an offline (pre-recorded) threat on this hardware, while kNN-VC is fast enough to run live.

### What this does and does not show

- It shows that a frozen WavLM representation with a small trained head, fused with a raw-
  waveform CNN, generalises from 7 TRAIN generators to most unseen ones (YourTTS, Pocket,
  Matcha, Supertonic: 0 accepted) but not to a modern zero-shot flow-matching cloner.
- It does not show performance on real phone calls, real family members, or replayed audio.
  All bona fide speech is read studio or audiobook speech (VCTK, LibriSpeech).
- One final set, one bundle, one freeze. The intervals above are Wilson intervals on
  clip-condition trials, which share clips; the speaker-bootstrap intervals (K9) are the honest
  ones for "how many families would be defeated".

## Verification (Phase 5 head)

| Check | Result |
|---|---|
| `backend/tests` on SQLite (includes 39 Kinvox-CM tests) | 148 passed |
| `backend/tests` on Postgres 16 | 148 passed |
| migrations from empty + `alembic check` (in `test_migrations.py`) | pass |
| `scripts/check_calibration.py` against the Phase 4 frozen fingerprint | OK, "likely-authentic enabled on: none" (Phase 4 policy untouched) |
| frontend build | pass |
| `frontend/e2e/passkey.cjs` (Chromium virtual authenticator) | all assertions pass: confirmed, cancelled, thief cannot answer, passkey login, removal |
| `frontend/e2e/product_matrix.cjs` (real models, Postgres) | every step as expected; a YourTTS clone saying the correct phrase is still `could_not_verify` (AASIST "cleared" it; blocked by `clone_detection_unvalidated`) |
| Kinvox-CM tests: holdout, leakage, deterministic partitions, artifact and checkpoint hashes, corrupted / wrong checkpoint, augmentation reproducibility, training smoke run, hard-negative provenance, fusion monotonic with missing signals, monotonic SASV, champion guards, final-set freeze guards, final-row computation, replay kit, app adapter fail-closed | pass |
| repository secret scan (key/token patterns over all tracked files, tracked binaries, env files) | no findings; only `backend/.env.example` |
| CI (GitHub Actions) | still BLOCKED — OWNER ACTION REQUIRED: every job ends in seconds with no steps (docs/CI_STATUS.md) |
