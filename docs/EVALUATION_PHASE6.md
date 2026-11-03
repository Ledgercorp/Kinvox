# Phase 6 evaluation: development record

Phase 6 asks one question: can an entirely open, locally runnable stack tell a genuine caller
from a modern target-speaker clone across unseen speakers, unseen synthesis families, unseen
recording domains and realistic telephone conditions, fast enough to matter during a live call?

This document is the **development record**. Every number in it comes from TRAIN and CALIB data
(plus the dev-eval generators and the development replay/diagnostic banks). Model selection,
anti-shortcut training, thresholds, streaming parameters and the two champion freezes were all
made on these numbers, so **none of them is evidence of security**. The frozen bar
(docs/KINVOX_CM_SECURITY_BAR_PHASE6.md, committed before any Phase 6 detector was trained) is
measured only on the untouched final set, once, after the freeze; that result is reported
separately.

Phase 5 is unchanged: docs/EVALUATION_PHASE5.md and its final numbers stand as historical
evidence and nothing here retunes, rescores or reuses them.

## 1. Data actually used

Genuine speech, by split (kinvox_ml/p6/gen6.py, partitions committed before any final
generation):

| Split | Corpora | Speakers | Clips | Construction label |
|---|---|---|---|---|
| TRAIN | vctk56 / librispeech | 43 / 170 | 1,720 / 255 | natural-utterance |
| TRAIN | speech_commands / audiomnist / fsdd | 165 / 38 / 6 | 1,650 / 379 / 240 | constructed-isolated-clips |
| CALIB | vctk56 / librispeech | 15 / 91 | 600 / 109 | natural-utterance |
| CALIB | speech_commands / audiomnist | 85 / 22 | 850 / 219 | constructed-isolated-clips |
| FINAL | crema_d / ears | 91 / 106 | 1,820 / 632 | natural-utterance (untouched) |

Every corpus built by concatenating isolated word or digit recordings carries
`construction = "constructed-isolated-clips"` and is never described as conversational or
telephone speech. Those corpora are capped at **25 % of the bona fide half** of every training
batch and of every threshold-fitting pool (`cap_constructed`, `balanced_weights` in
kinvox_ml/p6/heads.py, `eval6.cap_constructed`), and false-alarm budgets and streaming
parameters are fitted on natural genuine calls only. Constructed and natural genuine speech are
also reported separately everywhere (`bonafide_rejection_by_construction`).

Only **15 natural CALIB speakers** exist (VCTK56). This is the hard limit of the development
set: development results can never satisfy the bar's 30-speaker minimum, which is why the final
set is the authoritative measurement and why development numbers here are used for ranking, not
for claims.

## 2. Attack generators

Development spoof: FreeVC and Tortoise (seen in training), kNN-VC, Kitten, Pocket, Supertonic,
YourTTS and **ZipVoice** as held-out dev-eval families. ZipVoice was Phase 5's strongest failure,
so its presence in dev-eval preserves a partial regression comparison even though storage did not
permit adding it to the Phase 6 final set (see §11).

Every generator that counts toward a target-speaker clone row was audited first
(kinvox_ml/p6/capability6.py, docs/eval/phase6/generator_capability.json, criterion in
docs/eval/phase6/METHODOLOGY_AUDIT.md §1): TRAIN speakers only, audio held in memory, never
CM-scored, and it must place ≥ 80 % of conversions closer to a held-out utterance of the target
than to the source with a mean similarity gain ≥ 0.10 over the source-target baseline. kNN-VC is
the positive control. Generators that fail — including weak FreeVC output — remain
synthetic-speech training material labelled `synthetic_audio = true`,
`validated_target_impersonation = false`, and are excluded from clone-acceptance, SASV and
speaker-compromise rows. Fixed-voice TTS is never substituted for a cloning attack.

## 3. The experiment matrix

Three frozen SSL backbones (Whisper-base ONNX, HuBERT-Base, WavLM-Large), eight training modes
(plain, corpus-balanced, DANN, Group DRO, projection-DANN, matched, matched_plus,
matched+projection-DANN), two licence tracks (commercial-safe, research-only; research-only runs
are barred from ever becoming a champion). The full table with every probe is in
docs/eval/phase6/triage.{json,md}; docs/eval/phase6/dev_matrix.json holds the raw metrics.

Head: softmax over layer weights → LayerNorm → optional 256-d trainable bottleneck projection →
MLP(256→128) → logit, with an optional corpus branch behind a gradient-reversal layer. When the
projection exists the adversary attaches to the **projection**, not to the final head, so the
learned representation itself is pushed away from corpus identity.

## 4. Corpus shortcut: what we found

Corpus recoverability is measured at three depths as balanced-accuracy advantage over chance:

| | raw backbone | learned projection | detector embedding | natural corpora only (backbone → embedding) |
|---|---|---|---|---|
| Whisper (matched+proj-DANN) | 0.747 | 0.735 | 0.685 | 0.498 → 0.414 |
| HuBERT (matched+proj-DANN) | 0.743 | 0.619 | 0.276 | 0.494 → 0.113 |
| WavLM (Group DRO) | 0.746 | – | 0.603 | 0.496 → 0.365 |

All three frozen backbones expose **near-perfect recording-corpus identity** (advantage 0.74 of a
possible 0.75 over four classes; 0.50 of 0.50 between the two natural corpora). Head-level
anti-shortcut objectives barely move that: they reduce recoverability in the final embedding but
never remove it. Attaching the adversary to a trainable projection is the only thing that moves
the *representation* (HuBERT 0.743 → 0.619 → 0.276).

Whether the detector actually *depends* on that information is a separate question, and the
honest answer needed a control. We null the corpus subspace with INLP and compare against
removing the same **number** of directions at random (5 draws):
`ratio_vs_random = EER after corpus nulling / EER after random nulling`.

| run | EER before | after corpus nulling | after random nulling | ratio |
|---|---|---|---|---|
| wavlm-groupdro-commercial | 0.158 | 0.148 | 0.159 | **0.93** |
| whisper-matched_proj_dann-commercial | 0.206 | 0.219 | 0.205 | **1.07** |
| hubert-matched_proj_dann-commercial | 0.222 | 0.42 | 0.222 | **1.89** (guard fires) |

For most runs the ratio sits near 1: removing corpus identity costs no more than removing the
same number of arbitrary directions, so their spoof cue is **not routed through corpus
identity**, even though corpus identity is sitting right there in the features. That reframes the
unseen-family failures below as genuine generalisation weakness rather than a shortcut. Runs
whose ratio exceeds 1.5 are refused promotion outright (`champion6.GUARD_DEPENDENCE`), which is
what removed hubert-matched_proj_dann and several plain/balanced runs from contention.

Construction (constructed vs natural genuine speech) is recoverable at ~0.49 of 0.50 from every
backbone — the concatenated corpora are trivially distinguishable, which is exactly why they are
capped, separately labelled and excluded from the false-alarm budget.

## 5. Matched-domain / counterfactual training

kinvox_ml/p6/matched6.py builds 650 FreeVC **self-conversion** pairs: each bona fide TRAIN clip is
re-voiced using other clips of the *same* speaker as reference. Inside a pair, corpus, device,
channel, text, duration, trimming, loudness and sample rate are identical, so nuisance variables
carry no label information at all.

The result is a clear trap, and worth recording plainly. Matched-pairs-only training gives the
**best** genuine acceptance in the matrix (worst-corpus bona fide rejection 0.043 Whisper, 0.051
HuBERT, 0.090 WavLM) and the **worst** generalisation (unseen-family acceptance 1.000 HuBERT,
0.983 Whisper, 0.975 WavLM). With only one resynthesis process in the spoof half, the detector
learns FreeVC's resynthesis signature and nothing else. Matched pairs are useful only as an
*addition* to a diverse spoof set (`matched_plus`) or combined with the projection adversary
(`matched_proj_dann`), which is how the deployment champion was trained.

## 6. Where the detectors still fail (development)

Unseen-family acceptance, dev-eval generators, at each champion's operating point:

| generator (held out) | research champion (WavLM Group DRO) | deployment champion (Whisper matched+proj-DANN) |
|---|---|---|
| kNN-VC (retrieval VC) | 0.268 | 0.585 |
| ZipVoice (flow matching) | 0.234 | 0.302 |
| Supertonic (flow matching) | 0.042 | 0.217 |
| Kitten TTS | 0.078 | 0.200 |
| Pocket (continuous-latent AR LM) | 0.070 | 0.095 |
| YourTTS (VITS) | 0.078 | 0.047 |
| **aggregate unseen family** | **0.302** | **0.588** |

Retrieval voice conversion is the standing hole in both models: kNN-VC copies real speech frames,
so there is little synthesis artefact to find. Worst-corpus bona fide rejection is 0.148
(research) and 0.137 (deployment); telephone bona fide rejection is 0.018 and 0.015. Spoof
acceptance is worst in the telephone and room conditions for the deployment champion (0.657,
0.426) and in room for the research champion (0.380).

## 7. Speaker check, SASV and streaming

TitaNet + AS-norm with a TRAIN-only cohort. AS-norm is what makes the speaker check usable over
the phone at all: on CALIB, STANDARD telephone FRR is 0.356 with AS-norm versus 0.701 raw and
0.655 with z-norm, at FAR 0.0038. Spoof evidence always wins: every SASV variant keeps the hard
veto `cm_llr ≥ tau_cm → reject`, so speaker similarity can only reject more, never rescue a clip
the CM condemns (`monotonic_safety` in docs/eval/phase6/sasv_*.json).

SASV systems on calib-b, all thresholded to the cascade's target rejection on calib-a so they are
compared at equal user cost (docs/eval/phase6/sasv_research.json, sasv_deployment.json). Clone rows
count only validated target-speaker clones:

| system | research: clone acceptance / speakers defeated | deployment: clone acceptance / speakers defeated |
|---|---|---|
| cascade (AS-norm AND CM veto) | 0.137 / 37 of 64 | 0.310 / 49 of 64 |
| score-LR (+ veto) | **0.104 / 31 of 64** | **0.254 / 44 of 64** |
| embedding MLP (+ veto) | 0.143 / 38 of 64 | 0.300 / 50 of 64 |
| multitask (+ veto) | 0.110 / 32 of 64 | 0.282 / 49 of 64 |
| score-LR, **veto removed** | 0.366 / 46 of 64 | 0.397 / 48 of 64 |

The learned joint scores beat the plain cascade by a modest margin, and removing the spoof veto
roughly triples clone acceptance — which is the whole argument for keeping it. Every veto-bearing
system accepts **zero** strong-spoof trials; every no-veto variant accepts dozens (research: 219,
174, 70). Speaker-level compromise stays high in both tracks: on development data a determined
attacker defeats half to three quarters of attacked speakers at least once.

Streaming (CUSUM on per-window LLR, kinvox_ml/p6/streaming.py) with states
NORMAL/WATCH/SUSPICIOUS/HIGH_RISK, hysteresis, persistence and a support-run counter. A single
window can add at most `a_high / min_high_windows` to the accumulator, so no one spike can drive
an escalation by itself. On the 48 natural genuine dev calls and 77 clone calls (STANDARD):

| | research | deployment |
|---|---|---|
| genuine calls with any warning | 1/48 = 0.021 | 5/48 = 0.104 |
| constructed genuine calls with any warning | 0/39 | reported separately, not budgeted |
| clone calls reaching SUSPICIOUS | 30/77 = 0.390 | 31/77 = 0.403 |
| … within 10 s | 0.312 | 0.312 |
| median time to SUSPICIOUS | 5.0 s | 6.0 s |
| genuine HIGH_RISK, no injected spike | 2/158 | 2/158 |
| … with one injected max-LLR spike | 2/158 | 3/158 |
| **spike-attributable HIGH_RISK** | **0/158** | **1/158** |

Two readings matter here. First, the streaming layer converts clip-level quality into **fewer
false alarms** (2.1 % vs 10.4 % of genuine calls warned), not into faster detection — both tracks
reach SUSPICIOUS on only ~31 % of clone calls within 10 s, far short of the bar's T2 target of
80 %. Second, the bounded step holds: the one remaining spike-attributable escalation
(`g:speech_commands:b308773d:0`, deployment track) is a call where 71 % of the *unspiked* windows
already lean spoof and the accumulator sits at 3.47 before the spike; the spike contributes its
bounded 2.0 and a later genuine window carries it past the threshold. Driving that to zero is
possible by raising `min_high_windows`, at a measured cost in clone-detection speed — recorded as
an open decision for the owner rather than changed silently after seeing results.

## 8. Can the attacker out-run the detector? (real-time harness)

kinvox_ml/p6/rt_harness.py measures the attacker side on the same 4-core CPU, no GPU
(docs/eval/phase6/realtime_harness.json). These are upper bounds: a real attacker would use a GPU.

**Live voice conversion.** kNN-VC in 1 s chunks with 0.5 s of context, 6 target speakers:
real-time factor 0.23–0.33 (mean compute 0.23–0.31 s per 1 s chunk, worst chunk 0.43 s), target
matching-set preparation 0.5–2.1 s once per target. Live conversion is **comfortably real-time on
CPU**, adding ~1.28 s of end-to-end delay — within normal telephone latency tolerance.

**Answering a challenge.** Local ASR (whisper-base.en, sherpa-onnx, 2 threads) transcribes a 3.6 s
prompt in 0.53 s mean / 0.63 s p90. Coqui glow-tts and fast_pitch synthesise an answer in
0.07–0.70 s, and converting that answer into the target voice costs a further 0.33–0.68 s. End to
end:

| challenge type | ASR+TTS | ASR+TTS+kNN-VC |
|---|---|---|
| repeat phrase | 0.75–0.84 s | 1.12–1.21 s |
| random phrase | 0.76–1.00 s | 1.20–1.43 s |
| digits | 0.66–0.89 s | 0.99–1.22 s |
| arithmetic | 0.60–0.81 s | 0.95–1.16 s |
| reversed words | 0.64–0.81 s | 0.99–1.16 s |
| urgent statement | 0.87–1.23 s | 1.55–1.91 s |

**Against Kinvox's own clock.** Feature extraction costs 0.11 s (Whisper-base), 0.18 s (HuBERT) or
0.55 s (WavLM-Large) per 2 s window at a 1 s hop, so the research champion's backbone consumes
roughly half of each hop on four cores and the deployment champion about a tenth. That is not the
bottleneck — *evidence accumulation* is. Median time to SUSPICIOUS on development clone calls is
**5.0 s (research) / 6.0 s (deployment)**, and only ~31 % of clone calls reach SUSPICIOUS within
10 s at all.

The conclusion is uncomfortable and should be stated plainly: **on this hardware the attacker
answers a challenge in 0.6–1.9 s and sustains live conversion faster than real time, while Kinvox
needs 5–6 s of speech to raise a warning on the minority of clone calls it catches.** A
challenge-response exchange does not, on these numbers, out-run a CPU-only cloning pipeline, and
the T2 speed requirement in the bar is not met in development. Nothing here was tuned to make that
number look better, and it is the main reason the Phase 6 conclusion cannot be "Kinvox is fast
enough to protect a live call".

## 9. Mobile feasibility (MB1)

MB1 (frozen in the bar): int8 ≤ 150 MB **and** ≤ 0.5 s per 2 s window on one thread. Measured on
this container's x86 CPU as a proxy — not a phone (docs/eval/phase6/mobile.json):

| backbone | int8 size | 1-thread latency / 2 s window | MB1 |
|---|---|---|---|
| Whisper-base | 29.1 MB | 0.012 s | **pass** |
| HuBERT-Base | 95.2 MB | 0.658 s (int8 ONNX) | fail (latency) |
| WavLM-Large | 331.3 MB (est.) | 0.482 s (torch fp32) | fail (size) |

Core ML conversion could not be executed (coremltools no longer converts from ONNX and the
PyTorch weight hosts are unreachable from this container), so no on-device Apple measurement
exists; ExecuTorch export succeeds for both torch backbones.

## 10. Two champions, and why

The pre-registered promotion rule (Pareto on unseen-family acceptance and worst-corpus genuine
rejection, with the licence and corpus-dependence guards) selected
**wavlm-groupdro-commercial-s61**. That model fails MB1 on size. The frozen bar already required
mobile feasibility, but the promotion rule omitted it — a specification conflict, discovered
after development and before any final scoring. Rather than resolve it silently, it was escalated
and the owner's decision is recorded as Amendment 2 in the bar: **dual champions**, no threshold
changed, no promotion history rewritten.

| | Research champion | Deployment champion |
|---|---|---|
| run | wavlm-groupdro-commercial-s61 | whisper-matched_proj_dann-commercial-s61 |
| backbone | WavLM-Large | Whisper-base ONNX |
| unseen-family acceptance | 0.302 | 0.588 |
| worst-corpus bona fide rejection | 0.148 | 0.137 |
| corpus-dependence ratio | 0.932 | 1.068 |
| MB1 | fail (331 MB int8) | pass (29 MB, 0.012 s) |

Both are frozen before any final audio is scored, and both are evaluated **once** on the exact
same untouched final set. MB1 decides whether a model is deployable, not whether its research
result is valid. Their metrics are never combined and neither compensates for the other.

## 11. Known limitations of this development record

- **No untouched physical-replay partition.** VOiCES speakers, rooms and microphones entered
  TRAIN/CALIB/DEV before any replay partition was committed, so VOiCES is development data and
  cannot count as Phase 6 final replay evidence. It is reported as
  `development_diagnostics` only, the final replay row is hard-coded INSUFFICIENT DATA, and
  digital RIR/codec augmentation is **not** substituted for physical replay
  (docs/eval/phase6/METHODOLOGY_AUDIT.md §3).
- **ZipVoice is a dev-eval family, not a final one** (storage). The Phase 6 final report
  therefore loses the direct Phase 5 regression comparison; the dev-eval acceptance above is the
  closest available substitute.
- **15 natural CALIB speakers**, so no development number can meet the bar's speaker minimum.
- **Mobile numbers are an x86 proxy**, with no on-device Apple/Android measurement.
- **Corpus identity remains fully recoverable from all three frozen backbones.** The dependence
  control says the champions do not route their spoof decision through it, but the information is
  still there and a future training change could start using it; the guard stays in the
  promotion rule for that reason.

---

# Final evaluation (scored once, after the freeze)

Policy fingerprint `676dcf4cf8c9a079…`, frozen 2026-09-26T17:27:50Z with zero final generator output
in existence; scored 2026-09-27T14:52:30Z in a single pass over one untouched final set. Both frozen
champions saw identical data and identical code. Row-by-row numbers with confidence intervals:
docs/eval/phase6/FINAL-P6.md, raw: FINAL-P6.json. Nothing was retuned, and no threshold was changed
after seeing any of it.

Final data: 197 unseen speakers from two corpora never used in development (CREMA-D, EARS), 1,274
genuine trial windows under the plan's channel conditions, and 2,525 attack clips from generators
audited before use — TriAAN-VC as the one validated held-out target-speaker cloner (472 clips),
kNN-VC and FreeVC as validated seen-family controls, kNN-VC in 1 s chunks as the real-time attacker,
Toucan / Overflow / Neural-HMM as non-cloning synthetic families, Toucan-voice-search and VQMIVC as
lookalike/unvalidated diagnostics that are reported but never counted as clones.

## The result

**Both champions fail the frozen Phase 6 security bar, and they fail it broadly.** Of 25 rows, the
research champion meets **one** (A2) and the deployment champion meets **two** (G1, A2); five rows
are INSUFFICIENT DATA and every remaining row is NOT MET.

The core question Phase 6 asked — can an open, locally runnable stack reliably separate genuine
callers from modern target-speaker cloning across unseen speakers, architectures and channels, fast
enough to protect a live call — is answered **no** on this evidence.

The most load-bearing numbers, clip level, a clip counted as accepted if any of its four channel
conditions is accepted (the attacker-favourable reading; per-condition rates are in the JSON and are
roughly a third as high):

| | research | deployment | bar |
|---|---|---|---|
| held-out validated cloner (TriAAN-VC) accepted | 0.102 | 0.152 | ≤ 0.05 |
| seen-family clones on unseen speakers (kNN-VC, FreeVC) | 0.305 | 0.420 | ≤ 0.05 |
| real-time kNN-VC (1 s chunks) accepted | 0.464 | 0.616 | ≤ 0.05 |
| speakers defeated at least once | 55 of 59 | 56 of 59 | ≤ 10 % |
| clone calls reaching SUSPICIOUS within 10 s | 0.210 | 0.203 | ≥ 0.80 |
| median time to SUSPICIOUS | 11.5 s | 14.5 s | ≤ 6 s |
| 90th-percentile seconds fooled | 57 s | 56 s | ≤ 15 s |

Two failures are qualitatively different from the rest and worth separating:

- **The speaker check itself fails on this domain.** Impostor acceptance is 0.026 (IDENTITY) and
  0.041 (STANDARD) against targets of 0.005 and 0.02 — five and two times over. That is the TitaNet
  + AS-norm layer, not the countermeasure, measured on CREMA-D's short emotional sentences. Genuine
  acceptance collapses in the same domain: telephone 0.28 against a 0.80 requirement, noise+room
  0.58 against 0.75. Kinvox's speaker layer, calibrated on VCTK and LibriSpeech, does not transfer
  to this corpus at either end of the decision.
- **Two rows fail on sample size rather than on observed failures.** F2 (benign automation
  mislabelled) saw **zero** failures in 60 calls and R2 (clone speaking the issued challenge) 3 and 6
  failures in 163 clips; their Wilson upper bounds (0.060, and 0.053 / 0.078) simply cannot
  demonstrate the required 1 % and 5 %. Reported as NOT MET because that is what the frozen rule
  says, but the honest reading is "not demonstrated", not "observed to fail".

What did hold: A2 — no unseen *non-cloning* synthetic family is accepted against final voiceprints
at any meaningful rate (worst family Neural-HMM at 0.013 over 11,820 pairs, and Toucan voice-search
at 1 acceptance in 92,984 pairs). Kinvox rejects synthetic speech that is not aimed at a specific
person. It is target-speaker conversion that defeats it, which is exactly the threat Phase 6 was
about.

## Research vs deployment, kept separate

| | Research champion | Deployment champion |
|---|---|---|
| model | wavlm-groupdro-commercial-s61 | whisper-matched_proj_dann-commercial-s61 |
| held-out cloner accepted | **0.102** | 0.152 |
| seen-family clones | **0.305** | 0.420 |
| real-time VC | **0.464** | 0.616 |
| genuine acceptance, clean | 0.899 (just under the bar) | **0.922** (MET) |
| genuine calls warned (streaming) | **0/91** | 6/91 |
| MB1 mobile envelope | **FAILS** (331 MB int8) | **PASSES** (29 MB, 0.012 s) |
| bar rows met | 1 of 25 | 2 of 25 |

The research champion is consistently the stronger security model — roughly a third lower acceptance
on every clone row — and it does not fit on a phone. The deployment champion fits comfortably and is
materially weaker. Their metrics are not combined and neither excuses the other, so both conclusions
stand on their own:

- **Kinvox has not demonstrated the capability at all, at any resource budget.** The stronger
  model's ceiling is 10 % acceptance of a held-out cloner and 46 % of a real-time one; there is no
  "compress this and ship it" result waiting to be distilled, because the uncompressed result does
  not clear the bar either.
- **Kinvox does not have a deployable security model.** The only MB1-feasible champion fails the
  security bar by wide margins.

Both statements are worse than "Kinvox improved". Phase 6 did improve on Phase 5's development
numbers in places, and that improvement is irrelevant to this conclusion: the bar was written before
any Phase 6 detector existed precisely so that improvement could not be mistaken for security.
Accordingly **"Likely authentic" stays disabled, automatic call termination stays disabled, and no
LLM may end a call.**

## What the final set could not measure

- **Physical replay (P1, P2): INSUFFICIENT DATA, by construction.** VOiCES entered development
  before any replay partition was committed, so it is development data; the final bank holds its 264
  *source* recordings as a diagnostic (accepted as the speaker 0.947 research / 0.818 deployment —
  that is a development number about VOiCES sources, not replay evidence) and no physical replays at
  all. Digital RIR and codec augmentation was not substituted for physical replay. Phase 6 therefore
  says nothing about loudspeaker replay attacks.
- **EARS contributed no genuine trials.** Of the 197 final speakers, only the 91 CREMA-D speakers
  had enough clips for `roles()` to assign trial audio; all 106 EARS speakers gave enrolment and
  reference audio (so they are attack targets) but zero trials. Every genuine-side row — G1–G4, D1,
  I1, I2, F1, X3 — is therefore **single-corpus**, and D1 (worst-corpus rejection) is INSUFFICIENT
  DATA because it has only one corpus to compare. The unseen-domain claim holds for the attack rows
  and for enrolment, not for genuine acceptance.
- **Call-level rows are short of their sample requirement.** F1 and X3 have 91 genuine calls against
  a 100-call minimum, hence INSUFFICIENT DATA; the 138 clone calls behind T1–T3 do exceed their 60.
- **One planned target was unattackable**: `ears:p090` has too few clips for any reference audio, so
  59 of 60 planned targets were attacked. The generators skip such targets rather than crash.
- **ZipVoice is absent from the final set** (storage), so the direct Phase 5 regression comparison is
  lost; its dev-eval acceptance (0.234 research / 0.302 deployment) is the closest substitute.
- **Mobile numbers remain an x86 proxy.** No on-device measurement exists.

## Reproducing this

    python -m kinvox_ml.p6.freeze6 check          # 676dcf4cf8c9… must match FROZEN6.json
    python -m kinvox_ml.p6.eval_final6 data       # final bank, final calls, final enrolments
    python -m kinvox_ml.p6.backbones final whisper && python -m kinvox_ml.p6.backbones sess_final whisper
    python -m kinvox_ml.p6.speaker6 embed final
    python -m kinvox_ml.p6.backbones final wavlm  && python -m kinvox_ml.p6.backbones sess_final wavlm
    python -m kinvox_ml.p6.eval_final6 run        # refuses a second start

`FINAL_STARTED.json` records the single start; a second start, or any change to a frozen policy file,
is refused.

## Verification (Phase 6 head)

| Check | Result |
|---|---|
| `backend/tests` on SQLite | **188 passed, 1 failed** — `test_shipped_calibration_passes_and_is_conservative` (see below) |
| `backend/tests` on Postgres 16 | same: 188 passed, 1 failed |
| Phase 6 suite inside that (`tests/test_kinvox_p6.py`) | 38 passed |
| migrations from empty + `alembic check` | pass (in `test_migrations.py`) |
| `python -m kinvox_ml.p6.freeze6 check` | `676dcf4cf8c9…` matches FROZEN6.json, after the final run |
| `scripts/check_calibration.py` | **fails**, correctly — see below |
| frontend build | pass (45 modules, 212.7 kB) |
| `frontend/e2e/passkey.cjs` (Chromium virtual authenticator) | all assertions pass: confirmed, cancelled, thief cannot answer, passkey login, removal |
| `frontend/e2e/product_matrix.cjs`, `strong_check.cjs` | **not run**: both need the Coqui TTS models, which were deleted to free disk for the final set (hash-pinned, refetchable via `tts_models/p6/dl.py`) |
| repository secret scan (key/token patterns over all tracked files, tracked binaries, env files) | no findings; only `backend/.env.example` |
| CI (GitHub Actions) | **green** as of 2026-10-28, run 113 on head `1309f08`: both jobs pass, every backend step runs (SQLite tests, Postgres tests, migrations + `alembic check`, calibration guard). The account-level block that produced 98 step-less runs lifted on 2026-10-01; the first real runs then failed on a missing `ffmpeg` binary, now installed in the workflow (docs/CI_STATUS.md). |

### The failing test is the production calibration guard, and it is right

`app/authn/freeze.py` hashes nine production policy files, `app/voice.py` among them, and the
shipped `calibration.json` carries a `frozen` block from the **Phase 4** final evaluation. The
chunked-embedding change described above edits `app/voice.py`, so that fingerprint no longer
matches and the guard reports: *"policy files or calibration changed since the frozen final
evaluation (7313fea67d); that evaluation is now development data."*

That is the guard doing its job, and the statement is true. Three facts bound how much it matters:
the Phase 4 block itself records `security_bar: NOT MET`; no profile has
`clone_resistance_validated` and `provenance.security_bar` is null, so nothing is enabled on the
strength of it; and the code change is behaviour-preserving for every input the old code could
process (bit-identical below 110 s, and above ~123 s the old path raised instead of returning a
vector).

The guard offers two exits — remove the stale `frozen` block, or revert the change. Reverting is not
available: the Phase 6 final enrolments were computed with the chunked embedder, so reverting would
leave the repository unable to reproduce the numbers above. Removing the block edits a provenance
record, which is the owner's call, not mine. **Left failing deliberately, for the owner to resolve.**

**Resolved by the owner** (commit `cf36b27`, 2026-10-01): `scripts/check_calibration.py` now
separates the two concerns it had conflated. A frozen-policy-hash mismatch is an advisory
KNOWN-FAIL — the Phase 4 deliberate fail is accepted and recorded, not waived — while
`clone_resistance_validated` remaining false on every profile is a forever hard fail that the
advisory accept can never excuse. Malformed thresholds and an unsafe `validated` status stay hard
errors. The guard therefore passes on the shipped file without any provenance record being edited,
and the backend suite is green on that test.
