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

`scripts/eval_speaker.py` on the train + calib partitions only (24 enrolled speakers, 405
clips: 63 genuine trials, 1,449 impostor pairs, 144 YourTTS and 84 FreeVC clones, 72 + 42
clone challenge clips; the final fold was not touched). Each embedder is judged at its **own**
operating point: the threshold at which impostor acceptance is 0.5 % on this data. Raw JSON:
`docs/eval/SPEAKER-CHALLENGER-2026-09-24.json`. SpeechBrain ECAPA: BLOCKED (Hugging Face).

Decision rule stated before the numbers: the shipped embedder for the Phase 4 final run stays
Resemblyzer, because it is the only one with a calibration derived on the calib fold. A
challenger that wins here earns a re-calibration in a later phase, not a swap now.

### Genuine vs impostor

| Embedder | Clean EER | Clean FRR @ FAR 0.5 % | Telephone EER | Telephone FRR @ 0.5 % | Opus 7 kbps EER / FRR | Noise 10 dB EER / FRR |
|---|---|---|---|---|---|---|
| Resemblyzer GE2E (shipped) | 0.35 % | 1.6 % | 6.73 % | 33.3 % | 3.17 % / 20.6 % | 6.35 % / 33.3 % |
| **TitaNet-large** (NeMo, ONNX) | **0.00 %** | **0.0 %** | **0.28 %** | **1.6 %** | 0.24 % / 0.0 % | 0.14 % / 0.0 % |
| CAM++ VoxCeleb (3D-Speaker, ONNX) | 20.3 % | 52.4 % | 24.1 % | 55.6 % | 27.0 % / 60.3 % | 19.4 % / 55.6 % |

TitaNet separates speakers far better than Resemblyzer, above all on degraded channels: the
telephone-band false rejection at a fixed 0.5 % impostor rate drops from a third of genuine
clips to under 2 %. CAM++ (this ONNX export, fed raw 16 kHz audio) is not usable; with
VAD-trimmed input it was worse still (impostor scores up to 0.87). It stays in the registry
as rejected, with the numbers.

### Clone acceptance at each embedder's own FAR = 0.5 % threshold (speaker-cluster bootstrap 95 % CI)

| Clone set (dev) | Resemblyzer | TitaNet-large |
|---|---|---|
| YourTTS scam lines, clean (144 clips, 24 speakers) | 91.7 % [81.9, 98.6] | 90.3 % [83.3, 96.5] |
| YourTTS challenge phrases, clean (72, 24) | 30.6 % [18.1, 44.4] | 48.6 % [36.1, 62.5] |
| FreeVC scam lines, clean (84, 14) | 38.1 % [16.7, 59.6] | 20.2 % [3.6, 40.5] |
| FreeVC challenge phrases, clean (42, 14) | 23.8 % [7.1, 45.2] | 4.8 % [0.0, 11.9] |
| YourTTS scam lines, telephone | 38.2 % [25.0, 52.1] | 52.1 % [36.8, 66.7] |
| YourTTS scam lines, Opus 7 kbps | 61.1 % [44.4, 78.5] | 25.7 % [13.9, 41.0] |
| YourTTS scam lines, noise 10 dB | 52.1 % [36.1, 69.4] | 88.9 % [77.1, 97.2] |

Reading: a stronger speaker model does **not** solve clones. TitaNet accepts YourTTS clones of
the enrolled person about as often as Resemblyzer does (both around 90 % on clean audio),
because the clones genuinely carry the target's voice. Where Resemblyzer's telephone and codec
rejections of clones came partly from its poor channel robustness (it rejects genuine speakers
there too), TitaNet keeps genuine speakers and, on Opus, rejects more clones; on 10 dB noise it
accepts more. Clone resistance has to come from anti-spoofing, challenge and Path A, not from
the speaker model. The gain TitaNet offers is usability (R1/R2: far fewer genuine rejections on
phone-quality audio) and a cleaner impostor rate (R3).

### Cost (measured while other jobs ran; idle numbers in §10)

| Embedder | Weights | Load | Embed (median, 8 s clip) | RSS delta |
|---|---|---|---|---|
| Resemblyzer | 17 MB | 1.6 s | (cached in this run; ~0.3 s in `scripts/benchmark.py`) | +698 MB (torch) |
| TitaNet-large | 97 MB | 0.6 s | 289 ms | +356 MB |
| CAM++ | 28 MB | 0.5 s | 159 ms | +26 MB |

### What this means for the product

- TitaNet is the recommended embedder for a **future** re-calibration (CC-BY-4.0: attribution
  text must ship with it). It was not swapped in for the Phase 4 final run, so nothing here
  changes the frozen policy.
- The `Embedder` abstraction, per-model voiceprints and `KINVOX_EMBEDDER=titanet-large` make
  the swap a configuration and re-enrolment exercise, not a code change.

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

Composition (`docs/eval/clone_corpus_manifest_p4.json`, `docs/eval/partition_p4.json`):

| Item | Count |
|---|---|
| Target speakers (enrolled from 8 s, one genuine trial each) | 32 |
| Impostor-only speakers (one utterance, no enrolment) | 48 (`scripts/add_phase4_impostors.py`) |
| Impostor pairs available to R3 (every trial vs every other voiceprint) | (32 + 48) × 32 minus own = 2,528 per condition |
| YourTTS clones (seen generator): scam lines / challenge phrases | 224 / 64 |
| FreeVC clones (unseen by calibration, voice conversion): scam lines / challenge phrases | 224 / 64 |
| Tortoise v2 clones (unseen family, AR + diffusion): scam lines / challenge phrases | 97 / 64 |
| Strong Check sessions answered by Tortoise (4 clips each) | 20 sessions, 80 clips |
| Tortoise generation | median 31 s per clip on 4 CPU cores (2 autoregressive samples, 20 diffusion iterations), 2.3 h in total |
| Tortoise clone similarity to target (Resemblyzer, spot check of 5 speakers) | 0.79–0.90 (genuine trials 0.93–0.95; accept threshold 0.744) |

Channel conditions are applied by the harness at scoring time (clean, telephone, Opus 7 kbps,
MP3 27 kbps, noise 20 dB, noise 10 dB). No calib fold exists in this tree; the harness marks
YourTTS as the seen generator from the calibration file's provenance.

## 5. Frozen final run

PENDING: `scripts/eval_matching.py eval_data_p4 --final` output, bar rows R1–R16, per-generator
and per-speaker tables, speaker-cluster bootstrap intervals.

## 6. Adversarial harness: attacks 1–14

PENDING: `scripts/adversarial.py` table (docs/eval/ADVERSARIAL-<date>.md).

## 7. Strong Check against clones (attack 6)

PENDING: `scripts/strong_check_clones.py`.

What three browser E2E runs showed with a cooperative TTS caller (Coqui VCTK VITS) and the
shipped recogniser (Whisper tiny.en): the protocol and UI work end to end (a deliberately wrong
reversed-words answer fails the session at step 2 every time), but the *genuine* caller passed
all four steps in none of the three runs. Failures were recognition, not protocol: "36, 38, 68"
heard as "363868" (now accepted), "tooth winter lemon fourteen" heard as "Toothwind 1114",
"grandpa answer" heard as "From Ponce. Grand Ponce", "husband sun tower" heard as "Husband
Center". Part of this is the synthetic caller (VITS runs words together), part is tiny.en on
short out-of-context word lists. Consequence for R16: the Strong Check as shipped would reject
too many real callers; before it can be relied on, the recogniser must be measured on real human
speech (R10/R16 need ≥ 30 real speakers) and `whisper-base.en` (registered, hash pinned) should
be compared. This is a usability finding, not a security one: nothing here lets a clone through.

A fourth run with `KINVOX_ASR=whisper-base.en` (registered, hash-pinned, 74 MB int8) passed all
four steps for the cooperative caller ("ticket corner yellow 48", "dragon saddle", "53.99.96",
"11") and failed the sabotaged run at step 2, as it should. base.en is therefore the
recommended recogniser for the Strong Check; the default stays tiny.en until R10/R16 are
measured on real speakers, because a one-run pass is not a rate.

What the first browser E2E run also showed:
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

| Suite | Result |
|---|---|
| `backend/tests` on SQLite, fake models | 105 passed |
| `backend/tests` on Postgres 16, fake models | 105 passed |
| of which Phase 4: `test_webauthn.py` 16, `test_protocol.py` 8, `test_engine.py` lineage cases | pass |
| `alembic upgrade head` from empty + `alembic check` (in `test_migrations.py`), 0001 → 0007 | pass |
| `npm run build` | pass |
| `frontend/e2e/passkey.cjs` (virtual authenticator) | all assertions pass (§8) |
| `frontend/e2e/strong_check.cjs` | protocol and UI pass; genuine-caller pass only with base.en (§7) |

## 12. CI

BLOCKED — OWNER ACTION REQUIRED (docs/CI_STATUS.md). Nine runs, jobs failed within seconds,
no steps, no logs. Local suites are the verification source.
