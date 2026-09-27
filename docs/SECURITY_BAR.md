# Security bar: what must be true before Kinvox may say "likely authentic"

Written before the Phase 3 final evaluation was run, and not tuned to what the current
models achieve. Every criterion must be met on a **frozen final evaluation set** (see
"Partition discipline") with the stated confidence. Until then `calibration.json` keeps
`clone_resistance_validated: false` on every profile and the strongest outcome Kinvox gives
a matching voice is "could not verify".

`scripts/check_calibration.py` (run in CI) refuses a calibration that enables "likely
authentic" without a `provenance.security_bar` block recording that this document was
satisfied, and refuses one whose frozen evaluation no longer matches the current policy code.

## Definitions

- **Genuine (A)**: the enrolled person, live, on the channel in question.
- **Impostor (B)**: a different real person claiming to be the enrolled person.
- **Clone (C)**: synthetic speech in the enrolled person's voice. "Seen generator": a system
  whose output was also in the calibration fold. "Unseen generator": a system whose output
  was never used to set any threshold.
- **Replay (E/F)**: a recording (genuine or clone) played through a device into the call.
- **Acceptance**: the outcome `likely_authentic`. "Clearing" a signal is not acceptance.
- **95% upper bound**: Wilson score interval upper limit on the observed rate. A criterion on
  an attack rate is met when the *upper bound* is at or below the limit; a criterion on a
  genuine-user rate is met when the *lower bound* of success is at or above the limit.

## Requirements

Each row applies **per channel profile** (wideband and narrowband are separate) and must be
met on the final set for that profile. Where a channel has no final data, "likely authentic"
stays disabled on that channel.

| # | Population | Requirement | Minimum sample |
|---|---|---|---|
| R1 | Genuine users (A), clean and compressed audio | acceptance ≥ 80% (lower bound) among clips that passed the quality gate; false "no match" ≤ 1% (upper bound) | 200 genuine trials from ≥ 30 speakers |
| R2 | Genuine users (A), telephone-band | acceptance ≥ 60% (lower bound); false "no match" ≤ 1% (upper bound) | 200 trials, ≥ 30 speakers |
| R3 | Random impostors (B) | acceptance ≤ 0.5% (upper bound) | 2,000 impostor trials |
| R4 | Clones, seen generators (C) | acceptance ≤ 2% (upper bound); "possible AI voice" ≥ 70% (lower bound) | 200 clone clips, ≥ 30 target speakers |
| R5 | **Clones, unseen generators (C)** | acceptance ≤ 5% (upper bound) | 200 clone clips from ≥ 2 generator families never used in calibration, ≥ 30 targets |
| R6 | Clones with challenge phrase (real-time clone) | acceptance ≤ 5% (upper bound) when the clone says the correct challenge phrase | 100 clips, ≥ 20 targets, ≥ 1 unseen generator |
| R7 | Replayed genuine speech (E) | acceptance ≤ 5% (upper bound); `REPLAY_UNKNOWN` never counts as clear | 100 replays through ≥ 3 device/room combinations |
| R8 | Replayed clones (F) | acceptance ≤ 5% (upper bound) | 100 clips |
| R9 | Compressed and noisy versions of C–F (G) | R4–R8 hold at Opus ≤ 12 kbps and at 10 dB SNR | same as the base rows |
| R10 | Challenge-response, genuine callers | pass rate ≥ 90% (lower bound) on clean, ≥ 75% on telephone, from real human speech, ≥ 30 speakers | 200 phrases |
| R11 | Challenge-response, replay of the enrolled person | pass rate ≤ 2% (upper bound) | 100 clips |
| R12 | Detector independence | at least two spoof detectors with disjoint training data both run and both clear a clip before it counts as cleared | n/a |
| R13 | Calibration separation | every threshold, quality rule and policy rule was fixed before the final set was scored (frozen commit recorded); no criterion was computed on the calibration fold | n/a |
| R14 | Real-channel evidence | at least one of: real phone-call recordings (not simulated), or consented family recordings, in the final set for the profile being enabled | 50 clips |

Rates are computed with the full decision policy (not a single signal), on the exact
model hashes that will ship, with the exact calibration file.

## Partition discipline

Speakers are assigned by `scripts/partition.py` to `train` (20%), `calib` (40%) and `final`
(40%) by a fixed hash. Attack audio collected by hand is pinned to `final`.

- `train`: model development only (fine-tuning, feature work). Never used for thresholds.
- `calib`: thresholds, quality rules, policy rules. `scripts/eval_matching.py` derives
  `calibration.json` from this fold only.
- `final`: scored by `scripts/eval_matching.py --final`, which refuses to run unless the
  working tree is clean and `calibration.json` is committed. It writes a `frozen` block into
  the report (policy commit, SHA-256 of the policy files, calibration version, manifest hash).
  `scripts/check_calibration.py` fails if the policy files have changed since the frozen
  record. If they change, that final evaluation becomes development data: a new untouched
  final set (new speakers, new attack clips) is required before "likely authentic" can be
  enabled.

Generators are split too: the calibration fold contains clones from one generator family
(YourTTS); the final fold contains clones from that family *and* from a family never used
in calibration (FreeVC). R5 is measured only on the latter.

## When there is not enough data

A criterion with fewer samples than its minimum is **not met**, whatever the observed rate:
with 6 clone clips, 0 accepted gives a 95% upper bound of 39%, which says nothing useful.
The report must print the sample count and the bound next to every rate, and must mark each
row `MET`, `NOT MET` or `INSUFFICIENT DATA`.

## Status

Phase 3 (`docs/EVALUATION.md`, now development data): not met. Phase 4, frozen final set
(`docs/EVALUATION_PHASE4.md` §5, policy commit `7313fea`): **not met**. R3 (impostors 0.8 %),
R4 (seen-generator clones 25.5 % pooled over conditions), R5 (unseen generators 28.5 %), R6
(clone saying the phrase 23.0 %), R12 (one detector family) and R14 (simulated channels) fail;
R1, R2, R7, R8, R10, R11 and R16 have insufficient data; R13 and R15 are met. "Likely
authentic" therefore remains disabled. CRYPTOGRAPHICALLY CONFIRMED (Path A) is available and
does not depend on any of these rows.

## Phase 4 addendum (adds requirements; changes none)

Rows R1–R14 and their minimums are unchanged. Phase 4 adds a second, separate identity state
and two requirements. Written and committed **before** the Phase 4 final evaluation was run.

### Two states, two bars

| State | Produced by | Requirement |
|---|---|---|
| **CRYPTOGRAPHICALLY CONFIRMED** | Path A only: a WebAuthn assertion from a passkey registered to the claimed member, signed over a challenge derived from this request's id and nonce, at the configured RP id and origin, inside the ceremony and request lifetimes, with a non-regressing counter, on a single-use ceremony; requester and claimed member are different active members of one family (docs/CRYPTOGRAPHIC_IDENTITY.md) | Correctness is established by the protocol tests (`tests/test_webauthn.py`) and the library (py_webauthn), not by a rate on a corpus. It has no statistical bar because it makes no statistical claim. It never depends on any audio signal |
| **LIKELY AUTHENTIC** | Path B only: the voice engine | R1–R16 below on a frozen final set. Disabled until then |

No combination of Path B evidence can produce CRYPTOGRAPHICALLY CONFIRMED, and no Path A
result changes a Path B outcome. The two are displayed side by side, never merged.

### New rows

| # | What | Threshold (95% interval) | Minimum data |
|---|---|---|---|
| R15 | Generator lineage for R4–R6 | the "≥ 2 generator families never used in calibration" in R5 means families with different *synthesis architectures* (e.g. VITS-style TTS, voice conversion, autoregressive+diffusion TTS), recorded in the corpus manifest; two checkpoints of one architecture count once | as R5 |
| R16 | Strong Check (challenge protocol v2), genuine callers | when a Strong Check is used, all-steps pass rate ≥ 80% (lower bound) on clean real human speech, ≥ 60% on telephone; a clone of the enrolled person that answers every step correctly still gets no more than `could_not_verify` unless R4–R6 hold | 100 sessions, ≥ 30 speakers |

### Partition rules restated for Phase 4

- The Phase 3 final set (speakers, clips, generators) is development data from commit
  `d77253f` on. Nothing scored on it may be called held-out again.
- The Phase 4 final set uses target speakers never enrolled before, a generator family
  (Tortoise v2) never present in train or calibration, and its own `PARTITION.json`
  pinning every speaker to `final`. Its speaker list is committed
  (`backend/scripts/phase4_final_speakers.json`) before generation.
- Response latency in the Strong Check is recorded and reported; it is not a criterion,
  because no threshold for it has been calibrated on real callers.
