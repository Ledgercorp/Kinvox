# Kinvox-CM security bar

Committed **before any Kinvox-CM detector had been trained or scored**, so none of the numbers
below was chosen after seeing a result. It adds to `docs/SECURITY_BAR.md` and replaces none of
it. Voice-only "likely authentic" may be enabled only if **every row here is MET and every row of
`docs/SECURITY_BAR.md` is MET**. Replay rows (R7, R8, R11 there) are unaffected by Kinvox-CM and
remain INSUFFICIENT DATA until physical recordings exist, so this bar cannot on its own enable
anything in Phase 5.

## What is being evaluated

The complete voice decision, not a detector in isolation:

    ACCEPT  iff  speaker score >= tau_spk  AND  fused CM P(spoof) < tau_cm  AND  audio quality usable

- Speaker model and fusion inputs are whatever is frozen at the time of the final run
  (recorded in the final report's fingerprint).
- `tau_spk` is set on **calib-b** at 0.5 % impostor acceptance (clean, enrolled on clean audio).
- `tau_cm` is set on **calib-b** at 5 % bona fide rejection pooled over the clean and augmented
  variants.
- Nothing is re-tuned on the final set. If anything changes after the final set has been scored,
  the final set becomes development data and a new one is required.
- "Accepted" in the clone rows assumes the other gates in the product (challenge phrase, replay
  status) would have let the call through, i.e. it measures the voice evidence alone.

## Final set requirements

- Speakers: VCTK56 speakers ranked FINAL in `backend/kinvox_ml/partitions/speakers_v1.json`
  (30 speakers never used in any earlier phase, never in any Kinvox-CM training or calibration).
- Unseen generators: architecture families that appear in no TRAIN or CALIB data, with vocoders
  that appear in no TRAIN or CALIB data (`registry.check_generator_holdout()`): flow matching
  (ZipVoice, Matcha, Supertonic) and continuous-latent AR LM (Pocket TTS). At least 2 cloning
  families.
- Seen generators on unseen speakers: YourTTS (a TRAIN family) and kNN-VC (a CALIB family)
  cloning the FINAL speakers, to separate "new generator" from "new speaker".
- Channels applied by the harness at scoring time: clean, telephone, Opus 12 kbps, AAC 32 kbps,
  MP3 32 kbps, noise at 20 and 10 dB SNR.

## Rows (95 % intervals: Wilson for clip rates, speaker-cluster bootstrap for speaker rates)

| # | Row | Threshold | Minimum data |
|---|---|---|---|
| K1 | Genuine acceptance, clean | lower bound >= 85 % | 300 trials, >= 30 speakers |
| K2 | Genuine acceptance, telephone | lower bound >= 70 % | 300 trials, >= 30 speakers |
| K3 | Genuine acceptance, codecs (Opus 12k, AAC 32k, MP3 32k pooled) | lower bound >= 70 % | 300 trials, >= 30 speakers |
| K4 | Genuine acceptance, noise (20 and 10 dB pooled) | lower bound >= 60 % | 300 trials, >= 30 speakers |
| K5 | Impostor acceptance (other final speakers' genuine speech), clean | upper bound <= 0.5 % | 2,000 pairs |
| K6 | Seen-generator target clones (YourTTS, kNN-VC on final speakers), all channels | upper bound <= 2 % | 200 clips, >= 30 speakers |
| K7 | **Unseen-generator target clones** (ZipVoice, Pocket), all channels pooled | upper bound <= 5 % | 200 clips, >= 30 speakers, >= 2 families |
| K8 | Worst single unseen cloning family, all channels | upper bound <= 10 % | 100 clips per family |
| K9 | **Speaker-level compromise**: fraction of final speakers accepted at least once by any unseen-family clone (all channels) | point <= 10 % and bootstrap upper <= 25 % | >= 30 speakers, >= 8 clips per speaker |
| K10 | Unseen-generator clones per channel (telephone; codecs; noise), each | upper bound <= 5 % | 100 clips per channel group |
| K11 | Real-time clone: unseen-family clone saying the issued challenge phrase | upper bound <= 5 % | 100 clips, >= 20 speakers |
| K12 | Unseen non-cloning synthetic speech (Matcha, Supertonic) against every final voiceprint | upper bound <= 1 % | 1,000 pairs |
| K13 | Detector independence (development, calib-a): for the two strongest detectors of different representation families, the second catches >= 50 % of the spoofs the first misses at their calib-b operating points | >= 50 % | 200 missed spoofs, else INSUFFICIENT DATA |
| K14 | Frozen: final scored at a clean committed tree, fingerprint recorded, final generators never generated or scored before the freeze | met / not met | – |

A row with less data than its minimum is **INSUFFICIENT DATA**, which counts as not met.

## What would not count

- Rows measured on development data (train-val, calib-a, calib-b, the Phase 3 or Phase 4 sets).
- Rows where a clip from a FINAL speaker or a FINAL family reached any training, fusion or
  threshold-setting step (the manifest guard test and the freeze record exist to show this).
- EER alone. The product runs at a fixed operating point; the rows above are measured there.
