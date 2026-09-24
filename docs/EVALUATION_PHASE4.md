# Phase 4 evaluation

Status line: **the voice-only security bar is still NOT MET; "likely authentic" stays
disabled. Path A (trusted device) is implemented, tested and demonstrated in a browser with a
virtual authenticator.** Sections marked PENDING are filled in as the runs complete.

## 1. What changed since the Phase 3 final

- The Phase 3 final set became development data at commit `d77253f` (tag `phase3-baseline`
  is the last Phase 3 state). The policy files changed in Phase 4 (lineage-aware consensus), so
  `scripts/check_calibration.py` retired the Phase 3 freeze into
  `calibration.json → provenance.superseded_freezes`.
- No threshold, quality rule or detector threshold was changed. `calibration.json` values are
  the Phase 3 values; only the freeze block moved.
- New: passkeys and verification requests (Path A), challenge protocol v2 (Quick / Strong Check),
  detector lineage in the consensus, a CAM++ challenger embedder, ASVspoof-style metrics
  (`tdcf.py`), a Phase 4 final tree with Tortoise v2 as the unseen generator.

## 2. Speaker-verifier challenger (development data only)

PENDING: `scripts/eval_speaker.py` on the train + calib partitions (never the final fold):
EER per condition, clone acceptance at each embedder's own FAR = 0.5 % operating point,
channel degradation, latency and memory, for Resemblyzer (incumbent), CAM++ (3D-Speaker, ONNX)
and TitaNet-large (NeMo, ONNX). SpeechBrain ECAPA: BLOCKED (Hugging Face).

Decision rule stated before the numbers: the shipped embedder for the Phase 4 final run stays
Resemblyzer, because it is the only one with a calibration derived on the calib fold. A
challenger that wins here earns a re-calibration in a later phase, not a swap now.

## 3. Detector families

Available: AASIST, AASIST-L (one family: raw-waveform sinc front end, ASVspoof 2019 LA). The
consensus now needs two lineage-independent families before a clip counts as cleared by
"independent detectors"; with one family available it reports `independent_families_ran = 1`
and R12 stays NOT MET. SSL-based family (wav2vec2 / XLS-R / WavLM): BLOCKED, see
docs/OPEN_SOURCE_INTEGRATIONS.md §2.

## 4. Phase 4 final set

Built by `scripts/build_phase4_final.py` from `scripts/phase4_final_speakers.json`
(committed before generation). Targets: never-enrolled single-utterance LibriSpeech
train-clean-100 speakers with ≥ 13 s, hash-partition `train` first (38, never scored by any
harness run), then `final` (42, scored once as impostor audio in the Phase 3 final run, never
enrolled). Calib-partition speakers are excluded. Enrolment = first 8 s; genuine trial = the
remainder. Clones: Tortoise-TTS v2 (autoregressive + diffusion; Apache-2.0; official release
checkpoints, SHA-256 pinned), from the same 8 s reference, with reduced sampling
(1 autoregressive sample, 10 diffusion iterations) because full presets take many minutes per
utterance on 4 CPU cores. This is disclosed as a lower-fidelity setting of the generator.

Generator lineage: YourTTS = CALIBRATION generator (VITS-family TTS); FreeVC = DEVELOPMENT
generator (WavLM-bottleneck voice conversion); Tortoise = FINAL UNSEEN generator
(autoregressive + diffusion). Three architectures, none sharing a checkpoint lineage.

PENDING: speakers, clips per category, generation time.

## 5. Frozen final run

PENDING: `scripts/eval_matching.py eval_data_p4 --final` output, bar rows R1–R16, per-generator
and per-speaker tables, speaker-cluster bootstrap intervals.

## 6. Adversarial harness: attacks 1–14

PENDING: `scripts/adversarial.py` table (docs/eval/ADVERSARIAL-<date>.md).

## 7. Strong Check against clones (attack 6)

PENDING: `scripts/strong_check_clones.py`.

What the browser E2E already showed with a cooperative human-like TTS caller and real Whisper:
the phrase, reversed-words and sum steps are answered correctly; the numbers step failed in
the first run because Whisper transcribed "36, 38, 68" as "363868". The scorer now accepts the
exact glued digit run and requires exact-answer steps to appear as one ordered run starting at
the first expected token, after the same E2E showed that saying the word pair twice in the wrong
order satisfied the loose matcher. Both changes are in the challenge scorer, not in the voice
policy.

## 8. Path A: trusted device, end to end

`frontend/e2e/passkey.cjs` with Chromium's **virtual authenticator** (CTAP2, internal, user
verification on; no real device involved):

| Step | Result |
|---|---|
| Sam adds a passkey (password required) | credential stored, virtual authenticator holds 1 credential, sign count 1 |
| Mom asks Sam's device to confirm | REQUESTED → DELIVERED (Sam's inbox polled) → VERIFIED |
| Mom's screen | "Cryptographically confirmed · Sam's device confirmed this request", credential nickname and time |
| Sign count after confirmation | 2 |
| Mom cancels a second request | "Not confirmed. You cancelled the request."; Sam's inbox empties |
| Attacker with Sam's password but not the device | can log in, sees the request, taps "Yes, it's me"; the browser has nothing to sign with; the request stays DELIVERED and expires |
| Passkey sign-in (login purpose) | works; a login ceremony cannot answer a request (tested server-side) |
| Sam removes the device | Sam is no longer askable: "no voiceprint or device, use PIN" |

Server-side protocol tests: `backend/tests/test_webauthn.py` (16 tests, listed in
docs/CRYPTOGRAPHIC_IDENTITY.md).

## 9. Biometric handling with the new models

- Audio is decoded in memory (`_read_audio`) and never written to disk by the API; there is no
  temporary-file lifecycle because there are no temporary files.
- `SherpaSpeakerEmbedder` (CAM++/TitaNet) returns a vector like Resemblyzer; the same AES-GCM
  store (`app/voiceprints.py`) encrypts it; the model name is recorded on the voiceprint so a
  model switch forces re-enrolment instead of mixing spaces.
- No logging call in `app/` prints a vector or a waveform; evidence JSON carries scores,
  thresholds, statuses, hashes and transcripts, never embeddings or audio.
- Evaluation caches (`eval_cache/`, `eval_cache/speaker/*.npz`) hold embeddings of evaluation
  clips only, are gitignored, and are not readable by the app.
- Nothing under `models/`, `eval_data*/`, `eval_reports/` is committed.

## 10. Performance (idle CPU)

PENDING: `scripts/benchmark.py` per subsystem after all generation and evaluation finished.

## 11. Tests

PENDING: final counts for SQLite and Postgres, frontend build, E2E scripts.

## 12. CI

BLOCKED — OWNER ACTION REQUIRED (docs/CI_STATUS.md). Nine runs, jobs failed within seconds,
no steps, no logs. Local suites are the verification source.
