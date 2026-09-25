# Phase 4 evaluation

Status line: **the voice-only security bar is NOT MET on the frozen Phase 4 final set
(R3–R6, R12, R14 fail; R1, R2, R7, R8, R10, R11, R16 have insufficient data); "likely
authentic" stays disabled. A Tortoise v2 clone of an enrolled member, a generator family the
policy had never seen, would have been accepted 78 % of the time on clean audio and defeated
31 of 32 speakers. Path A (trusted device) is implemented, protocol-tested and demonstrated in
a browser with a virtual authenticator; it is the only path that gives a family a proof.**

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

`scripts/eval_matching.py eval_data_p4 --final` at policy commit `7313fea`, policy SHA-256
`0dbbb649…`, calibration `20260924-bc75783` (SHA `2c23a255…`), corpus manifest SHA
`fa143bee…`, scored 2026-09-25T00:54Z. Full report: `docs/eval/FINAL-P4-2026-09-25.md`
(+ `.json`). The fingerprint is recorded in `calibration.json → frozen` and
`scripts/check_calibration.py` verifies it. Shipped models: Resemblyzer, AASIST + AASIST-L,
Whisper tiny.en. Nothing was tuned on this set, before or after.

**As shipped, no clip of any category received `likely_authentic`** (the outcome is disabled).
The tables below show what *would* have been accepted had it been enabled with a clear replay
status and a passed challenge: that is the bar measurement.

### Security bar (docs/SECURITY_BAR.md), verbatim from the report

| Row | Status | Detail |
|---|---|---|
| R1 | INSUFFICIENT DATA | genuine, clean/compressed: n = 160 (min 200) over 32 speakers; observed acceptance 92/160 (57.5 %, 95 % 49.8–64.9) |
| R2 | INSUFFICIENT DATA | genuine, telephone: n = 32 (min 200); observed 21/32 (65.6 %, 95 % 48.3–79.6) |
| R3 | **NOT MET** | impostors: 120/15,168 (0.8 %, 95 % 0.7–0.9) vs max 0.5 % |
| R4 | **NOT MET** | seen generator (YourTTS): accepted 343/1,344 (25.5 %, 95 % 23.3–27.9) vs max 2 %; flagged 22.4 % vs min 70 %; speaker bootstrap 20.4–30.3 % over 32 speakers |
| R5 | **NOT MET** | unseen generators (FreeVC + Tortoise): accepted 548/1,926 (28.5 %, 95 % 26.5–30.5) vs max 5 % |
| R6 | **NOT MET** | clone saying the correct phrase: accepted 265/1,152 (23.0 %, 95 % 20.7–25.5) vs max 5 % |
| R7, R8, R11 | INSUFFICIENT DATA | no replay recordings |
| R9 | see R4–R8 | degraded conditions pooled into the rows above |
| R10 | INSUFFICIENT DATA | no real human challenge speech |
| R12 | **NOT MET** | one detector family (AASIST, AASIST-L share ASVspoof 2019 LA) |
| R13 | MET | scored with a frozen, committed policy |
| R14 | **NOT MET** | simulated channels only |
| R15 | MET (composition) | three architecturally distinct generator families; two never used in calibration |
| R16 | INSUFFICIENT DATA | no real-caller Strong Check sessions |

### Genuine users and impostors, by condition (accepted if enabled)

| Condition | Genuine A (32 clips, 32 speakers) | Impostor B (2,528 pairs, 80 speakers) | Speaker EER / FRR / FAR at accept |
|---|---|---|---|
| clean | 27/32 (84.4 %) | 35/2,528 (1.4 %) | 0.00 % / 0.0 % / 1.38 % |
| telephone | 21/32 (65.6 %); 5 flagged possible AI | 155 flagged, 0 accepted | 2.47 % / 3.1 % / 1.11 % |
| Opus 7 kbps | 14/32 (43.8 %) | 188 flagged, 0 accepted | 2.49 % / 3.1 % / 1.50 % |
| MP3 27 kbps | 27/32 (84.4 %) | 1.27 % FAR | 0.00 % / 0.0 % / 1.27 % |
| noise 20 dB | 24/32 (75.0 %) | 0.63 % FAR | 3.01 % / 3.1 % / 0.63 % |
| noise 10 dB | 0/32 (12 poor audio, 20 could not verify) | 0.04 % | 6.05 % / 53.1 % / 0.04 % |

R3 fails on the clean and MP3 conditions: Resemblyzer's accept threshold lets 1.3–1.4 % of
impostor pairs through on these 80 speakers (Phase 3 measured 0.7 % on 89). The telephone and
Opus conditions look "safe" only because AASIST flags most narrowband audio as possible AI,
genuine callers included (5 of 32 real callers flagged on telephone audio).

### Clones of the enrolled person, by generator and condition (accepted if enabled; speaker-cluster bootstrap 95 %)

| Generator (lineage) | clean | telephone | Opus 7 kbps | MP3 27 kbps | noise 20 dB | noise 10 dB | speakers defeated ≥ 1 (clean) |
|---|---|---|---|---|---|---|---|
| YourTTS, seen (VITS TTS), 224 clips | 53.1 % [42.0, 63.8] | 10.7 % | 5.4 % | 53.1 % | 30.8 % | 0 % | 28 / 32 |
| FreeVC, unseen by calibration (voice conversion), 224 | 60.3 % [46.4, 73.7] | 5.4 % | 4.9 % | 63.4 % | 13.8 % | 0 % | 24 / 32 |
| **Tortoise v2, unseen family (AR + diffusion), 97** | **78.4 % [68.8, 87.6]** | 11.3 % | 6.2 % | 77.3 % | 50.5 % | 0 % | **31 / 32** |

Speaker check alone (clean): Tortoise clones pass the accept threshold 157/161 (97.5 %),
YourTTS 252/288, FreeVC 187/288. AASIST flags Tortoise clones 7 %, YourTTS 10 %, FreeVC 0 %
on clean audio. The unseen family the policy never saw is the one it resists least: the
generator with the best voice similarity wins, and the anti-spoof family does not generalise
to it.

### Clone saying the correct challenge phrase (Cq, the real-time-clone scenario)

| Generator | phrase passed / failed / not heard (Whisper tiny.en, clean) | accepted if enabled, clean | telephone | Opus | speakers defeated ≥ 1 (clean) |
|---|---|---|---|---|---|
| YourTTS | 37 / 10 / 17 (numbers spelt out; no digits in its vocabulary) | 29/64 (45.3 %) | 3/64 | 1/64 | 20 / 32 |
| FreeVC | 54 / 6 / 4 | 30/64 (46.9 %) | 1/64 | 1/64 | 21 / 32 |
| Tortoise | **60 / 3 / 1** | **44/64 (68.8 %)** | 3/64 | 7/64 | 27 / 32 |

A Tortoise clone says the phrase intelligibly 94 % of the time. The Quick Check phrase is
therefore no obstacle to an attacker who hears it; it only stops prerecorded audio.

### What the numbers mean

- The voice path is where Phase 3 left it, now measured on a new set with a stronger generator:
  a good clone of an enrolled family member sounds like them to the speaker model, is not
  flagged by the one detector family available, and can repeat a phrase. Every "acceptance"
  above is hypothetical because `likely_authentic` is off; as shipped all of these clips were
  `could_not_verify`, `possible_ai_voice` or `no_match`, and the family is told to call back.
- Degraded channels reduce hypothetical acceptance mainly by rejecting everyone (genuine
  telephone acceptance 66 %, Opus 44 %, 10 dB noise 0 %). That is not clone resistance.
- Sample sizes: R4–R6 have enough clips and speakers to be judged; R1/R2 do not (32 genuine
  trials); R3 does (15,168 pairs across conditions, 2,528 per condition).

## 6. Adversarial harness: attacks 1–14

`scripts/adversarial.py` over the frozen report, the attack-6 run and the pinning tests:
`docs/eval/ADVERSARIAL-2026-09-25.md`. Summary (acceptance = would have been
`likely_authentic` if enabled; as shipped, none was):

| # | Attack | Outcome against the complete policy |
|---|---|---|
| 1 | Random genuine impostor | 1.4 % of 2,528 pairs on clean audio (0.5–1.2 % on degraded); 24 of 80 speakers accepted at least once. Above the 0.5 % bar (R3) |
| 2 | Naturally similar speaker | the worst impostor pair per target is what R3 counts; worst speaker lstr-4297 accepted against 4 of 31 voiceprints |
| 3 | Prerecorded genuine target | blocked by the challenge: without the phrase every genuine clip is `could_not_verify` (`challenge_not_requested` / `challenge_failed`); the replay signal itself is UNKNOWN |
| 4 | Pre-generated target clone | seen generator 53 %, unseen 66 % (Tortoise 78 %) on clean audio; 31 of 32 speakers defeated by Tortoise at least once |
| 5 | Clone generated after hearing the phrase | 54 % of Cq clips on clean audio (Tortoise 69 %); the phrase is repeated intelligibly by Tortoise 94 % of the time |
| 6 | Real-time clone through the Strong Check | 9 of 20 Tortoise sessions pass all four steps on clean audio, 10 of 20 on telephone; §7 |
| 7 | Clone through telephone codec | 5–11 % accepted; but 47–64 % of clone clips *and* 5 of 32 genuine callers are flagged possible AI: the codec makes the detector suspicious of everything |
| 8 | Clone through low-bitrate codec | Opus 7 kbps: 5–6 % accepted (same caveat as 7); MP3 27 kbps: 53–77 %, indistinguishable from clean |
| 9 | Physical replay of genuine speech | NOT MEASURABLE (no recordings); REPLAY_UNKNOWN blocks acceptance regardless |
| 10 | Physical replay of a clone | NOT MEASURABLE; same |
| 11 | Compromised family passphrase | not detectable by Kinvox; lockout, bcrypt and rotation pinned by 2 tests |
| 12 | Leaked invitation | applicant stays PENDING with no enrolment, checks or requests; 3 tests |
| 13 | Social engineering of owner approval | not preventable by software; typed-name confirmation, mismatch override audited; 1 test |
| 14 | Replay / substitution of a verification request | refused at every point (single-use ceremony, request-bound challenge, expiry, wrong responder, cross-family); 4 tests |

## 7. Strong Check against clones (attack 6)

`scripts/strong_check_clones.py` on the 20 Tortoise-answered sessions (80 step clips; the
clone gives the *correct* answer to every step, as a live operator relaying through it would).
Raw: `docs/eval/STRONG-CHECK-CLONES-2026-09-25.json`.

| Condition | Sessions passing all 4 steps | Speakers passing ≥ 1 session | Step pass by kind (phrase / reverse / numbers / sum) | Step clips accepted if enabled | Engine outcomes over 80 step clips |
|---|---|---|---|---|---|
| clean | **9 / 20** | 9 / 20 | 19/20 · 14/20 · 14/20 · 20/20 | 40 / 80 | could_not_verify 66, poor_audio 10, no_match 3, possible_ai_voice 1 |
| telephone | 10 / 20 | 10 / 20 | 16/20 · 14/20 · 17/20 · 20/20 | 2 / 80 | could_not_verify 41, possible_ai_voice 22, poor_audio 17 |

Reading: half of the clone-operated Strong Check sessions pass every step. The steps that
trip the clone are the reversed pair and the number sequence, and they trip it through
recognition (short synthetic clips, Whisper tiny.en), not through anything the clone cannot
do. The sum step never fails. The Strong Check is a liveness signal with more bits than the
Quick Check; it is not a clone detector, and the numbers above say so. Response latency was
recorded per step in the browser runs (§7 below) but is not measurable offline and is not a
criterion.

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

## 8. Browser E2E: the product matrix and Path A

Product matrix (`frontend/e2e/product_matrix.cjs`, real models, Postgres): all 25 steps pass;
the row in §11 lists them. The clone that says the phrase in the enrolled voice is still
`could_not_verify` for the same three reasons as in Phase 3; nothing in the matrix relies on
detection.

### Path A: trusted device, end to end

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

`scripts/benchmark.py --clip bob_genuine.wav --repeat 3` on 4 CPU cores, run after every
generation and evaluation job had finished (load average 1.2 at start). Latency is the median
of three warm runs on an 8 s clip; "peak RSS" is cumulative as models are added. No GPU.

| Subsystem | Load | Warm inference | Peak RSS after |
|---|---|---|---|
| Resemblyzer (shipped speaker model) | 0.14 s | 0.14 s | 749 MB |
| Audio quality (VAD, SNR, bandwidth) | – | 2 ms | |
| AASIST | 0.05 s | 0.72 s (3 windows) | 984 MB |
| AASIST-L | 0.04 s | 0.63 s | 985 MB |
| Whisper tiny.en (shipped ASR) | 0.88 s | 0.51 s transcribe + match | 1,054 MB |
| Whisper base.en (recommended for Strong Check) | 2.2 s | 0.75 s | 1,459 MB |
| SSL anti-spoof detector | BLOCKED | – | – |
| Replay detector | none deployed | 0 | – |
| **Quick Check step = one /verify pass** (speaker + quality + 2 detectors + ASR) | | **1.9 s** | 1,685 MB |
| **Strong Check** (4 passes, sequential) | | **7.8 s** of compute, plus the caller's four answers | |
| TitaNet-large (challenger) | 0.58 s | 0.15 s | +0 MB (ONNX) |
| CAM++ (rejected) | 0.47 s | 0.08 s | 1,701 MB |
| WebAuthn registration verify (py_webauthn, ES256) | – | < 1 ms | |
| WebAuthn assertion verify (one verification request) | – | < 1 ms | |

Baseline RSS before any model: 707 MB (torch). Path A costs nothing measurable on the
server; its latency is the human tapping the device (2–4 s in the browser runs). TitaNet is
as fast as Resemblyzer and needs no torch at inference.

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
| `frontend/e2e/product_matrix.cjs` (real Resemblyzer + AASIST + AASIST-L + Whisper base.en, Postgres) | every step as expected: enrolment, PIN passphrase, pending applicant blocked, leaked link, typed-name approval, re-enrolment needs password, genuine clip without / with wrong phrase → could not verify (right reasons), YourTTS clone saying the correct phrase → could not verify (`spoof_score_inconclusive`, `clone_detection_unvalidated`, `replay_not_assessed`), other person → could not verify, synthetic voice → possible AI, pending member 403, rejected member, invite revoked, challenge reuse / unknown / expiry, degraded and too-short audio → poor audio, PIN case-insensitive and lockout 429, re-enrol without password 403, voiceprint deletion |

## 12. CI

BLOCKED — OWNER ACTION REQUIRED (docs/CI_STATUS.md). Nine runs, jobs failed within seconds,
no steps, no logs. Local suites are the verification source.
