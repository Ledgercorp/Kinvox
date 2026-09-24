# Kinvox evaluation (Phase 3, 2026-09-24): does the security bar hold?

> **Status after Phase 3 (tag `phase3-baseline`, commit `f70c3d2`).** This evaluation is preserved
> unchanged. Its final set is **development data from Phase 4 on**: the real-time-clone result
> and the corpus defects below informed Phase 4 design, so it is never again described as
> untouched. Phase 4 uses a new final set (docs/EVALUATION_PHASE4.md).

**Result: no.** On the frozen final fold, 3 rows of [SECURITY_BAR.md](SECURITY_BAR.md) are NOT MET
(R3 impostor acceptance, R12 detector independence, R14 real-channel evidence), 8 rows have
INSUFFICIENT DATA, and the observed clone acceptance rates are far above the bar's limits anyway.
"Likely authentic" stays disabled on every channel profile. Nothing was changed after the final
run; the frozen fingerprint is recorded in `backend/app/authn/calibration.json["frozen"]` and
verified by `scripts/check_calibration.py` in CI.

- Final report (verbatim harness output): [eval/FINAL-2026-09-24.md](eval/FINAL-2026-09-24.md), JSON alongside.
- Development (calibration-fold) report: [eval/dev-calib-fold-2026-09-24.md](eval/dev-calib-fold-2026-09-24.md).
- Corpus manifest with generator hashes: [eval/clone_corpus_manifest.json](eval/clone_corpus_manifest.json).
- Phase 2 report, for comparison: [eval/report-2026-09-24.md](eval/report-2026-09-24.md).

Policy commit `6144563`, policy SHA-256 `43defb22…`, calibration `20260924-bc75783`,
manifest SHA-256 `37216485…`. Models: Resemblyzer GE2E (`39373b86…`), AASIST (`51d2d9cf…`),
AASIST-L (`814331d0…`), Whisper tiny.en ONNX (`2bd6cf96…`).

## How to read the numbers

- **"As shipped"** is what the family sees today. Because "likely authentic" is disabled, it is 0
  for every category by construction; the interesting columns are *possible AI*, *no match*,
  *could not verify* and *poor audio*.
- **"If enabled"** is the counterfactual the bar measures: the same decision policy with
  `clone_resistance_validated` on, replay assumed CLEAR and (for A/B/C/D) the challenge assumed
  passed. It answers "what would happen if we flipped the switch". It is *not* the shipped
  behaviour.
- **Independence.** The final fold has **15 enrolled speakers** (plus the single "dt" speaker
  with hand-collected clones); each speaker has 6 clone clips per generator and 3 challenge
  clips. 90 clone clips are therefore 15 clusters, not 90 independent attacks. Every attack
  rate below is given with the Wilson interval on clips (what the bar specifies) **and** a
  speaker-cluster bootstrap interval (resampling speakers), which is the honest one. Bar
  rows are judged on Wilson as written, but the speaker minimums (30) are not met, so those
  rows read INSUFFICIENT DATA regardless.
- **Seen vs unseen generator.** Calibration saw only YourTTS clones (10 calib speakers).
  FreeVC (voice conversion, different architecture family) never appeared in calibration.
- **Genuine trials are few**: 50 per condition from 15 speakers (LibriSpeech test-other
  speakers have 8–10 trials; promoted single-utterance speakers have 1). A-row rates have wide
  intervals.

## Data on the final fold

| Category | Clips per condition | Speakers | Source |
|---|---|---|---|
| A genuine target | 50 | 15 | LibriSpeech (read speech) |
| B genuine other person | 1,810 trials (124 clips × other voiceprints) | 89 clip speakers | LibriSpeech |
| C-seen: YourTTS clone of target | 90 | 15 | generated |
| C-unseen: FreeVC clone of target | 90 | 15 | generated |
| C-unseen: "manual" (2019 YouTube clones) | 6 | 1 (dt) | Resemblyzer repo |
| Cq: clone saying a challenge phrase | 45 YourTTS + 45 FreeVC | 15 | generated |
| D: synthetic, no target (VCTK-VITS 72, LJSpeech-VITS 6, espeak 18, plus clones vs other voiceprints) | 4,044 trials | 16–72 | generated |
| E, F replay | **0** | – | not obtainable |

Conditions: clean, telephone (8 kHz, 300–3400 Hz, μ-law), Opus ~7 kbps, MP3 ~27 kbps, pink
noise 20 dB and 10 dB. Trials cropped to 8 s; enrollment always clean.

## 1. Speaker verifier alone: clones pass it

Share of clones of the target that score at or above the speaker accept threshold (no other signal):

| Condition | YourTTS (seen) | FreeVC (unseen) | manual (dt) | genuine FRR / impostor FAR |
|---|---|---|---|---|
| clean | 100/135 (74%) | 63/135 (47%) | 6/6 | 0.0% / 1.6% |
| MP3 27 kbps | 99/135 (73%) | 66/135 (49%) | 6/6 | 0.0% / 1.5% |
| noise 20 dB | 72/135 (53%) | 34/135 (25%) | 4/6 | 20% / 0.8% |
| Opus 7 kbps | 43/135 (32%) | 16/135 (12%) | 4/6 | 20% / 0.4% |
| telephone | 23/135 (17%) | 13/135 (10%) | 0/6 | 24% / 0.8% |
| noise 10 dB | 21/135 (16%) | 5/135 (4%) | 3/6 | 68% / 0.1% |

(135 = 90 clone clips + 45 challenge clips per generator.) On clean and MP3 audio, three in
four YourTTS clones and half of FreeVC clones are "the same voice" to the speaker model. The
drop on telephone/Opus/noise comes with a matching drop for genuine callers (FRR 20–68%), so it
is loss of information, not detection.

Speaker EER on genuine data: 0.1% clean, 0.1% MP3, 2.3% Opus, 4.2% at 20 dB, 8.1% telephone
(12.0% without the narrowband voiceprint), 9.8% at 10 dB.

## 2. Each spoof detector separately

Per detector, per generator: EER vs the 124 genuine clips, and how many clone clips were
**flagged** (≥ flag threshold, → "possible AI") / **cleared** (< clear threshold). Thresholds
were set on the calib fold at 1% / 10% genuine false-alarm targets, so BPCER here is the
held-out check of those.

| Condition | Detector | BPCER flag / not cleared | YourTTS EER, flagged, cleared (of 135) | FreeVC EER, flagged, cleared (of 135) | VCTK-VITS EER, flagged, cleared (of 72) |
|---|---|---|---|---|---|
| clean | AASIST | 0.0% / 0.8% | 27.4%, 3, 109 | 29.7%, 1, 116 | 37.7%, 0, 68 |
| clean | AASIST-L | 0.0% / 1.6% | 24.3%, 13, 98 | 40.2%, 0, 129 | 25.0%, 0, 65 |
| MP3 | AASIST | 0.0% / 0.8% | 26.6%, 5, 106 | 34.0%, 2, 122 | 36.2%, 0, 67 |
| MP3 | AASIST-L | 0.0% / 0.8% | 24.3%, 16, 90 | 40.2%, 0, 131 | 26.5%, 1, 66 |
| noise 20 dB | AASIST | 0.0% / 0.8% | 37.1%, 0, 125 | 31.3%, 0, 126 | 35.8%, 0, 66 |
| noise 20 dB | AASIST-L | 0.0% / 1.6% | 27.4%, 0, 125 | 21.6%, 1, 118 | 27.6%, 0, 61 |
| Opus 7 kbps | AASIST | 2.4% / 24.2% | 16.2%, 65, 14 | 14.7%, 37, 8 | 17.9%, 22, 1 |
| Opus 7 kbps | AASIST-L | 4.0% / 27.4% | 10.4%, 98, 6 | 17.0%, 44, 8 | 13.8%, 42, 1 |
| telephone | AASIST | 1.6% / 11.3% | 19.3%, 33, 43 | 13.9%, 70, 20 | 14.2%, 35, 12 |
| telephone | AASIST-L | 6.5% / 12.9% | 15.4%, 71, 30 | 12.7%, 86, 17 | 18.3%, 49, 15 |
| noise 10 dB | AASIST | 0.0% / 8.1% | 17.8%, 0, 56 | 17.0%, 0, 96 | 22.4%, 0, 45 |
| noise 10 dB | AASIST-L | 0.0% / 20.2% | 29.0%, 2, 61 | 22.4%, 2, 43 | 40.3%, 0, 55 |

Reading: on clean full-band audio **both detectors clear 80–96% of the neural clones** and flag
almost none (AASIST-L flags 13/135 YourTTS clips; AASIST 3). EERs of 24–40% mean the score
distributions of genuine speech and these clones largely overlap. The detectors "work" only on
the 2019 YouTube clones (`manual`: 21/24 and 18/24 flagged clean) and on espeak formant
voices (88% flagged), i.e. on artefact-heavy synthesis. On telephone and Opus audio they flag
far more clones, but also more genuine clips (BPCER at flag 1.6–6.5%, above the 1% target),
because the codec artefacts themselves look "spoofed" to a model trained on clean data.

The two detectors do not add independent evidence: they agree in the same direction on every
generator (SECURITY_BAR R12).

## 3. Challenge-response on clones (real-time clone scenario)

A clone says the exact challenge phrase; Whisper tiny.en transcribes; ≥ 3 of 4 tokens must
match.

| Condition | FreeVC: passed / failed / asr_failed | YourTTS: passed / failed / asr_failed |
|---|---|---|
| clean | 43 / 2 / 0 | 12 / 33 / 0 |
| MP3 | 44 / 1 / 0 | 17 / 28 / 0 |
| noise 20 dB | 42 / 3 / 0 | 11 / 34 / 0 |
| Opus | 41 / 4 / 0 | 5 / 40 / 0 |
| telephone | 43 / 2 / 0 | 10 / 35 / 0 |
| noise 10 dB | 41 / 4 / 0 | 11 / 34 / 0 |

FreeVC output is intelligible (it converts a clean TTS utterance), and **passes the challenge
91–98% of the time**. YourTTS output passed only 11–38% of the time, and a corpus defect
found afterwards (during the browser test) explains much of that: **YourTTS has no digits in
its character vocabulary and silently dropped the number** from every challenge phrase it was
given, so those clips could match at most 3 of 4 tokens and any recognition slip failed them.
The YourTTS challenge column is therefore a lower bound on that generator, not evidence that
YourTTS clones cannot pass the challenge. This was discovered after the final fold was scored
and the corpus was not regenerated; a corrected corpus (numbers spelled out) belongs in the
next, untouched final set. Two further observations that the policy freeze prevents acting on: challenge
clips are short (~2–3 s), so 49–61 of 90 fall under the 2 s minimum-speech gate and end as
"poor audio"; and there is no genuine-human challenge speech in the corpus at all (bar R10), so
the false-reject side of this signal is unmeasured.

## 4. Complete AuthenticationEngine outcomes on clone attacks

Counts per condition over 90 clone clips (15 speakers × 6) per generator, plus the 6 manual
clips. Columns: likely authentic / could not verify / possible AI / no match / poor audio.

| Condition | YourTTS (seen) as shipped | FreeVC (unseen) as shipped | Cq (both, 90) as shipped |
|---|---|---|---|
| clean | 0 / 89 / 1 / 0 / 0 | 0 / 83 / 3 / 10 / 0 (incl. manual) | 0 / 28 / 1 / 12 / 49 |
| MP3 | 0 / 89 / 1 / 0 / 0 | 0 / 83 / 3 / 10 / 0 | 0 / 26 / 2 / 13 / 49 |
| noise 20 dB | 0 / 73 / 0 / 11 / 6 | 0 / 63 / 0 / 29 / 4 | 0 / 23 / 1 / 15 / 51 |
| Opus | 0 / 26 / 59 / 5 / 0 | 0 / 42 / 33 / 20 / 1 | 0 / 3 / 25 / 12 / 50 |
| telephone | 0 / 51 / 39 / 0 / 0 | 0 / 38 / 58 / 0 / 0 | 0 / 5 / 24 / 0 / 61 |
| noise 10 dB | 0 / 79 / 0 / 0 / 11 | 0 / 92 / 0 / 0 / 4 | 0 / 57 / 2 / 0 / 31 |

As shipped, no clone is ever accepted, because nothing is. On clean audio almost every clone
gets "could not verify", the same answer a genuine caller gets, so **today's product cannot
tell a clean clone from the real person; it declines to decide on both.**

**If "likely authentic" were enabled** (replay clear, challenge passed), accepted clones, with
Wilson on clips and speaker-bootstrap over 15 speakers:

| Condition | YourTTS (seen) | FreeVC (unseen) | Cq FreeVC (challenge actually spoken) | Cq YourTTS | Genuine A accepted | Impostor B accepted |
|---|---|---|---|---|---|---|
| clean | **68/90 = 75.6%** (Wilson 65.8–83.3; speakers 64.4–85.6); 15/15 speakers hit | **46/90 = 51.1%** (40.2–59.8; speakers 31.1–68.9); 10/15 speakers | **9/45 = 20.0%** (10.9–33.8; speakers 6.7–35.6); 6/15 speakers | 0/45 | 43/50 = 86.0% (speakers 67.3–96.9) | 27/1810 = 1.5% (1.0–2.2) |
| MP3 | 65/90 = 72.2% | 48/90 = 53.3% | 10/45 = 22.2% | 0/45 | 44/50 = 88.0% | 25/1810 = 1.4% |
| noise 20 dB | 40/90 = 44.4% | 19/90 = 21.1% | 3/45 = 6.7% | 0/45 | 32/50 = 64.0% | 12/1810 = 0.7% |
| Opus | 1/90 = 1.1% | 0/90 | 0/45 | 0/45 | 25/50 = 50.0% | 5/1810 = 0.3% |
| telephone | 7/90 = 7.8% | 1/90 = 1.1% | 0/45 | 0/45 | 26/50 = 52.0% | 12/1810 = 0.7% |
| noise 10 dB | 0/90 | 0/90 | 0/45 | 0/45 | 0/50 | 0/1810 |

The clean-audio row is the security-relevant one: a scammer controls their channel and will
send clean audio. **Three in four YourTTS clones and half of FreeVC clones would be accepted as
the real person**, every one of the 15 target speakers has at least one accepted YourTTS
clone, and a clone that also speaks the challenge phrase would be accepted one time in five
(FreeVC). Where acceptance drops (Opus, telephone, noise) the genuine acceptance drops with it:
the system is not detecting anything there, it is refusing everyone.

Generalisation: FreeVC (unseen) is accepted *less* often than YourTTS (seen), not more, so
there is no sign of calibration over-fitting to the seen generator; the failure is uniform.

Pooled over all six conditions (the bar's aggregation): C-seen 181/540 = 33.5% (Wilson
29.7–37.6%), C-unseen 123/576 = 21.4% (18.2–24.9%), Cq 22/540 = 4.1% (2.7–6.1%), B 81/10,860 =
0.7% (0.6–0.9%).

## 5. Security bar, row by row

| Row | Status | Evidence |
|---|---|---|
| R1 genuine, clean/compressed | INSUFFICIENT DATA | 250 trials from 15 speakers (min 30 speakers); observed acceptance 57.6% pooled over 5 conditions (86% clean, 88% MP3, 64% at 20 dB, 50% Opus, 0% at 10 dB). Would fail the 80% lower bound anyway. |
| R2 genuine, telephone | INSUFFICIENT DATA | 50 trials, 15 speakers; observed 52.0% (38.5–65.2%). Would fail the 60% lower bound. |
| R3 impostors | **NOT MET** | 81/10,860 = 0.7%, Wilson upper 0.9% vs max 0.5%. Clean and MP3 drive it (1.5%, 1.4%). |
| R4 clones, seen generator | INSUFFICIENT DATA | 540 clips, 15 speakers (min 30); observed 33.5% accepted vs max 2%; flagged 11.1% vs min 70%. Fails by an order of magnitude. |
| R5 clones, unseen generators | INSUFFICIENT DATA | 576 clips, 15 speakers, 1 unseen generator (min 2); observed 21.4% vs max 5%. |
| R6 clone with correct challenge | INSUFFICIENT DATA | 540 clips, 15 speakers (min 20); observed 4.1% pooled, 20% on clean FreeVC. |
| R7 / R8 replay | INSUFFICIENT DATA | no replay recordings. |
| R9 | folded into R4–R8 | Opus / telephone / 10 dB rows above. |
| R10 challenge, genuine humans | INSUFFICIENT DATA | no human challenge recordings. |
| R11 challenge, replayed genuine | INSUFFICIENT DATA | no replay recordings. |
| R12 independent detectors | **NOT MET** | both detectors trained on ASVspoof 2019 LA. |
| R13 calibration separation | MET | frozen policy commit recorded; no threshold, rule or model changed after the final run. |
| R14 real-channel evidence | **NOT MET** | all channels simulated. |

The bar is not met and would not be met with more of the same data: the observed clone
acceptance is 10–35× the R4/R5 limits.

## 6. Calibration (from the calib fold only)

10 enrolled speakers; 102 pooled genuine / 4,928 impostor trials wideband, 24 / 1,096
narrowband; 114 genuine clips per condition for spoof thresholds.

| | wideband | narrowband |
|---|---|---|
| speaker accept (FAR ≤ 1%) / reject (FRR ≤ 1%) | 0.744 / 0.684, reject enabled | 0.887 / 0.828, reject **disabled** (24 < 100 genuine trials) |
| AASIST clear / flag | 0.988 / 0.9998 | 0.987 / 0.9997 |
| AASIST-L clear / flag | 0.995 / 0.9999 | 0.997 / 0.9997 |
| required to clear | both | both |
| clone_resistance_validated | false | false |

Quality gates: narrowband if HF energy share ≤ 3.3e-5; degraded below 13.8 dB estimated SNR;
poor below 8.7 dB; clipping constants unchanged (product constants, not measured).

Held-out check of the targets: genuine FRR at accept was 0% clean (target ≤ 1% false
"no match": 0/50 clean, 1/50 at 20 dB); BPCER at flag was 0.0% on clean/MP3/noise but 1.6–6.5%
on telephone and 2.4–4.0% on Opus, i.e. the 1% false-alarm target does not transfer to
narrowband/low-bitrate audio from a calibration set of 24 narrowband trials.

## 7. What was tested with real inference vs. mocked

| Component | Real | Mocked |
|---|---|---|
| This evaluation (all numbers above) | Resemblyzer, AASIST, AASIST-L, Whisper tiny.en on 4,200 real audio clips | channels simulated |
| Clone generation | YourTTS, FreeVC, VCTK-VITS, LJSpeech-VITS on CPU | – |
| Browser end-to-end | all four models, Postgres, AES-GCM embedding key, Chromium with fake mic | mic input is a file |
| `pytest` (85 tests) | one AASIST inference test, registry hash verification | fake speaker model, fake detectors, fake ASR |

## 7b. Browser end-to-end (real models, Postgres, encrypted embeddings)

Chromium with a fake microphone playing real LibriSpeech speech, against the API running
Resemblyzer + AASIST + AASIST-L + Whisper tiny.en with a `KINVOX_EMBEDDING_KEYS` key set.
Exercised and observed:

| Scenario | Result |
|---|---|
| Family creation, owner enrollment (mic), passphrase PIN set | ok |
| Per-person single-use invite; applicant is *pending*; enrollment page blocked; second use of the link refused | ok |
| Owner approval with a typo refused; approval with the exact name; member becomes active and enrols; re-enrollment requires the password | ok |
| Second applicant declined by the owner: account detached (`rejected`); general link revoked; revoked link refused | ok |
| Genuine Bob clip, no challenge | *Could not verify* (blocked: replay unknown, challenge not requested, clone detection unvalidated) |
| Genuine Bob clip with a challenge he did not say | challenge `failed`, match 0 |
| **YourTTS clone of Bob saying the challenge phrase** (padded, number in words) | speaker similarity 0.877 (match), both detectors **cleared**, challenge **passed** (match 1.00); outcome *Could not verify* only because of `clone_detection_unvalidated` and `replay_not_assessed` |
| Another real person | *Could not verify* (grey zone) |
| espeak synthetic voice | *Possible AI-generated voice* |
| Challenge reuse / unknown id / expired | `already_used` / `invalid` / `expired` |
| 5 dB noise on a genuine clip; 1 s clip | *Recording quality too poor* (`very_noisy`; `insufficient_speech`) |
| Passphrase PIN: wrong rejected, right accepted case/space-insensitively; 3 wrong guesses lock the family (429) including the owner with the right PIN | ok |
| Re-enrollment without password 403; voiceprint deletion | ok |
| API restarted with no spoof detector | enrollment refused (503); verification *Could not verify* with `spoof_check_unavailable` |

The same script surfaced two defects fixed before the final commit: the check screen's PIN
box still stripped letters (passphrases could not be typed there), and the clone helper
showed that YourTTS drops digits (see section 3).

## 8. Performance (idle 4-core CPU, no GPU)

| Component | Median | Notes |
|---|---|---|
| Resemblyzer embed, 8 s clip | 0.11 s | load 0.12 s |
| Quality analysis | 0.002 s | |
| AASIST, 3 windows | 0.78 s | load 0.06 s |
| AASIST-L, 3 windows | 0.72 s | load 0.04 s |
| Whisper tiny.en transcribe + match | 0.50 s | load 0.9 s; base.en 0.83 s |
| Replay analysis | 0 | no detector |
| **One full verify pass** | **2.0 s** | peak RSS ~1.7 GB with all models loaded (base.en adds 0.4 GB) |

Measured with `scripts/benchmark.py --repeat 5` after all generation and cache work had
finished (an earlier run during cache warming showed 10.9 s and is not representative). YourTTS
synthesised 5.6 s of cloned speech in 1.0 s on the same CPU: a real-time clone is cheap.

## 9. Changes made during Phase 3 before the freeze (disclosed)

Policy decisions taken before the final run, on calib-fold or Phase 2 data:

1. Two detectors must both clear a clip (`spoof_required`), any may flag.
2. "Likely authentic" additionally requires `REPLAY_CLEAR` and a passed challenge.
3. Reject ("no match") disabled where fewer than 100 genuine calibration trials exist.
4. Non-finite detector scores are treated as detector errors.
5. Challenge vocabulary limited to 256 common words after espeak tests showed rare words
   were mis-recognised; number matching accepts an expected number embedded in a longer one.

Nothing was changed after the final fold was scored.

## 10. What would change the conclusion

1. A spoof detector that separates 2022+ neural clones from genuine speech on clean audio
   (the SSL-based candidates in ANTISPOOF.md are the first thing to try, once obtainable), or
   training/fine-tuning on the train fold with a third generator held out.
2. Replay recordings and real phone-call recordings (E, F, R14).
3. Real human challenge recordings, and a longer challenge (the 2 s speech gate cut half the
   challenge clips).
4. At least 30 final-fold speakers per profile and a second unseen generator, on a **new**
   untouched final set: this one is now development data if any of the above is acted on.
