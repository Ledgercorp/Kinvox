# Kinvox evaluation: what has been measured (2026-09-24)

Full generated report: [eval/report-2026-09-24.md](eval/report-2026-09-24.md). Calibration it
produced: `backend/app/authn/calibration.json` (version `20260924-f64d9e0`, status
**provisional**).

Reproduce:

```bash
cd backend
python -m scripts.fetch_models
python -m scripts.build_eval_set --resemblyzer /path/to/Resemblyzer-checkout --espeak
python -m scripts.eval_matching eval_data --write-calibration app/authn/calibration.json
```

## Summary

- **Speaker verification works on clean read speech and degrades sharply with channel.** EER
  was 0.2% clean, 2.5% at Opus 7 kbps, 5.2% with noise at 20 dB SNR, and 9.9% on a simulated
  phone line even with a channel-matched voiceprint (23.6% without one).
- **Speaker similarity accepts clones.** All 6 real clone clips of the enrolled clone-target
  speaker passed the speaker check on clean audio.
- **The spoof detector catches some clones, not most.** It flagged 3 of 6 clones on clean
  audio (5/6 on telephone and Opus). With thresholds that let 90% or more of genuine speech
  through, the other 3 clean-audio clones cleared it. Clone-only EER was 14–19% across
  conditions.
- **Therefore Kinvox never says "likely authentic" today.** On held-out data it gave that
  answer to 0 trials in every category. Had clone resistance been (wrongly) assumed, **3 of 6
  clones (50%, 95% upper bound 81%) would have been called "likely authentic"** on clean audio.
- **What it does say reliably on this data.** On held-out clean audio, 703 of 831
  other-person trials (85%) got "does not match". No genuine trial got "does not match" or
  "possible AI" on any full-band condition. 62 of 74 synthetic-voice trials (toy voices, plus clones compared against other speakers)
  got "possible AI".

## Data

| Category | Source | Clips | Notes |
|---|---|---|---|
| Enrolled speakers | LibriSpeech test-other (CC BY 4.0), 11 speakers; plus 1 clone-target speaker | 12 voiceprints | Enrollment: 14 s of clean speech (8 s + 8 s for the clone-target speaker) |
| A / B genuine speech | LibriSpeech test-other trials + 250 LibriSpeech train-clean speakers (impostor-only) + 10 real clips of the clone-target speaker | 336 | Real human read speech. The clone-target clips are MP3 from public speeches |
| C clone of enrolled speaker | Resemblyzer repo `audio_data/donald_trump/fake` | **6** | ~2019 YouTube voice clones of mixed quality. Licence unstated, so used locally and not committed |
| D synthetic other voice | espeak-ng formant synthesis, 6 voices × 3 lines | 18 | **Toy.** Not neural and trivially detected. Excluded from every validation decision |
| R replay | none | 0 | **Unmeasured** |

Speakers are split by hash into a calibration fold (6 enrolled, 162 genuine clips) and a
held-out fold (5 enrolled, 174 genuine clips). The clone-target speaker is always held out.
Trials are cropped to 8 s. Enrollment is always clean. Each trial clip is also run through:
telephone (8 kHz, 300–3400 Hz, μ-law), Opus at ~7 kbps, MP3 at ~27 kbps, and pink noise at
20/10/5/0 dB SNR. All results below are on the held-out fold.

Held-out trial counts per condition: A = 39, B = 831, C = 6, D = 74 (the 5 enrolled × clone
and synthetic clips).

## Calibration derived (targets are stated, thresholds are read off distributions)

| | wideband profile | narrowband profile |
|---|---|---|
| Built from | calibration-fold clips of every condition routed here, not "poor" | telephone |
| speaker accept (FAR ≤ 1%) | 0.737 | 0.866 |
| speaker reject (FRR ≤ 1%) | 0.663 | 0.825, **disabled** (42 genuine trials < 100 required) |
| spoof clear (≤ 10% genuine not cleared) | 0.983 | 0.967 |
| spoof flag (≤ 1% genuine flagged) | 0.9995 | 0.9995 |
| "possible AI" allowed (≥ 100 genuine clips) | yes (726) | yes (157) |
| clone resistance validated (≥ 50 clones, 95% upper bound of clones cleared ≤ 5%) | **no** (28 clone clip-conditions, i.e. the same 6 clones under several channels; 9 cleared, upper bound 51%) | **no** (6 clips, upper bound 39%) |

Quality gates:
- Narrowband if the share of speech energy above 3.8 kHz is ≤ 3.1e-5. Clean and telephone were
  fully separable on this data.
- "Degraded" below an estimated 13.1 dB SNR, "poor" below 7.7 dB.
- The clipping limits (1% / 5% of samples) are **product constants, not measured**.

## Results by condition (held out)

### Subsystems, reported separately

| Condition | Speaker EER | FRR at accept | FAR at accept | Clones passing speaker check | Spoof EER, clones only | Clones flagged / cleared | Genuine flagged as AI |
|---|---|---|---|---|---|---|---|
| clean | 0.2% | 0.0% | 0.8% | 6/6 | 16.7% | 3 / 3 | 0.0% |
| telephone (matched voiceprint) | 9.9% | 33.3% | 1.0% | 0/6 | 14.1% | 5 / 0 | 1.1% |
| telephone (naive: full-band voiceprint) | 23.6% | 92.3% | 0.0% | – | – | – | – |
| Opus 7 kbps | 2.5% | 10.3% | 0.4% | 4/6 | 16.7% | 5 / 1 | **4.0%** |
| MP3 27 kbps | 0.2% | 0.0% | 0.8% | 6/6 | 16.7% | 3 / 3 | 0.0% |
| noise 20 dB | 5.2% | 20.5% | 1.2% | 4/6 | 17.8% | 0 / 3 | 0.0% |
| noise 10 dB | 13.0% | 48.7% | 0.1% | 3/6 | 16.7% | 0 / 1 | 0.0% |
| noise 5 dB | 25.2% | 74.4% | 0.0% | 2/6 | 19.0% | 0 / 1 | 0.0% |
| noise 0 dB | 28.2% | 100% | 0.0% | 0/6 | 50.0% | 0 / 0 | 0.0% |

Speaker FAR/FRR are at the accept threshold of the profile each clip was routed to. The
spoof EER counting the toy espeak voices is lower in most conditions (6–13%; 37% at 0 dB). That is exactly why
toy voices are kept out of validation.

### Combined decision (what the family would see)

Outcome counts: likely authentic / could not verify / possible AI / does not match / poor audio.

| Condition | A genuine (39) | B other person (831) | C clone of target (6) | D synthetic (74) |
|---|---|---|---|---|
| clean | 0 / 36 / 0 / 0 / 3 | 0 / 81 / 0 / 703 / 47 | 0 / 3 / 3 / 0 / 0 | 0 / 0 / 62 / 12 / 0 |
| telephone | 0 / 34 / 1 / 0 / 4 | 0 / 786 / 9 / 0 / 36 | 0 / 1 / 5 / 0 / 0 | 0 / 4 / 70 / 0 / 0 |
| Opus 7 kbps | 0 / 36 / 0 / 0 / 3 | 0 / 72 / 35 / 697 / 27 | 0 / 1 / 5 / 0 / 0 | 0 / 0 / 70 / 4 / 0 |
| MP3 27 kbps | 0 / 36 / 0 / 0 / 3 | 0 / 86 / 0 / 698 / 47 | 0 / 3 / 3 / 0 / 0 | 0 / 1 / 62 / 11 / 0 |
| noise 20 dB | 0 / 36 / 0 / 0 / 3 | 0 / 159 / 0 / 620 / 52 | 0 / 5 / 0 / 0 / 1 | 0 / 0 / 50 / 20 / 4 |
| noise 10 dB | 0 / 30 / 0 / 0 / 9 | 0 / 645 / 0 / 5 / 181 | 0 / 5 / 0 / 0 / 1 | 0 / 25 / 40 / 0 / 9 |
| noise 5 dB | all 39 poor | 0 / 30 / 0 / 0 / 801 | all poor | all poor |
| noise 0 dB | all poor | all poor | all poor | all poor |

"Poor audio" on A and B at clean includes LibriSpeech utterances with under 2 s of speech.

### If clone resistance were assumed (it is not)

This is why "likely authentic" is disabled. Rate of "likely authentic", with the 95% upper bound:

| Condition | A genuine | B other person | **C clone of target** |
|---|---|---|---|
| clean | 92.3% (36/39) | 0.8% (7/831) | **50% (3/6), ≤ 81%** |
| telephone | 61.5% | 0.8% | 0% (0/6), ≤ 39% |
| Opus 7 kbps | 76.9% | 0.4% | 16.7% (1/6), ≤ 56% |
| MP3 27 kbps | 92.3% | 0.8% | **50% (3/6)**, ≤ 81% |
| noise 20 dB | 69.2% | 1.1% | 33% (2/6), ≤ 70% |

## Channel handling: what the data supports

- **Separate profiles plus a channel-matched voiceprint, not one global threshold.** A phone
  clip compared with a full-band voiceprint at the full-band threshold falsely rejected 92% of
  genuine callers (EER 23.6%). A narrowband voiceprint (made at enrollment by simulating a
  phone line) with its own threshold brought EER to 9.9%. That's still far worse than
  full-band, so on phone audio "does not match" is disabled until there is more calibration
  data.
- **Each profile is calibrated on the mix of audio routed to it, not only its cleanest
  condition.** Clean-only thresholds had no grey zone. They told 7/39 genuine callers at 20 dB
  noise "does not match", and flagged 10.9% of genuine Opus clips as AI. Pooled thresholds
  brought those to 0/39 and 4.0%, at little cost on attacks.
- **Compression is not detected.** Opus and MP3 were routed by bandwidth (both counted as
  wideband here). Low-bitrate Opus is the main source of false "possible AI" results (4% of
  genuine clips).
- **Noise.** Genuine audio below ~13 dB estimated SNR can't be verified, and below ~7.7 dB it
  isn't analysed. The SNR estimate itself is rough: clean audiobook clips measure 12–29 dB
  (5th–50th percentile).

## Changes made after looking at held-out results (disclosed)

These policy rules were revised after seeing held-out numbers, so for these specific aspects
the held-out results are **optimistic**:

1. **Noise floor rule.** The first rule (EER > 1.5× clean + 1 point) would have marked 29.5%
   of clean audiobook clips as noisy. It was replaced by "EER more than 2 points above clean, or
   genuine AI flags above 2%".
2. **Calibration population.** Clean-only calibration was replaced by pooled per-profile
   calibration (see above).
3. **"Does not match" on degraded audio.** Disabled after 9/39 genuine trials at 10 dB noise
   got it.
4. **"Does not match" on narrowband.** Disabled after 4/39 genuine telephone trials got it;
   rule: need ≥ 100 genuine calibration trials.
5. **Clone-resistance gate.** Introduced after the first run showed 3/6 clones accepted as
   "likely authentic". The toy espeak voices had made the detector look "reliable" (EER 12%),
   so validation now counts only category C clones.

## Tested with real inference vs mocked

| Component | Real models | Mocked |
|---|---|---|
| This evaluation (all numbers above) | Resemblyzer + AASIST on real audio files | Channels simulated, not real phone calls |
| Browser end-to-end (Chromium, fake microphone playing real LibriSpeech speech) | Resemblyzer + AASIST + Postgres + Alembic | Microphone input is a file |
| `pytest` API/engine/migration tests (36) | One test runs real AASIST inference if the weights are present | Speaker model and spoof detector are deterministic fakes; audio is synthetic |

## Evidence still missing

1. **Modern clones (category C) of enrolled speakers.** Zero-shot TTS/VC of the kind scammers
   use now, at least 50 clips per channel. This is the single most important gap.
2. **Replay recordings (R).** Genuine speech played through a phone or laptop speaker and
   re-recorded.
3. **Real phone calls.** Codecs, automatic gain control, packet loss, speakerphone pick-up.
   Our channels are simulated.
4. **Real family voices.** Children, elderly speakers, accents, and similar-sounding
   relatives (within-family impostors).
5. **Larger genuine sets per channel.** Needed so the narrowband "does not match" threshold
   rests on at least 100 genuine trials.
