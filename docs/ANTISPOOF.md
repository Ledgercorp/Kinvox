# Synthetic-speech detection: model choice and limits

Kinvox's speaker model (Resemblyzer) answers *"does this sound like the enrolled person?"*.
A voice clone is built to make that answer "yes". So a second, independent signal asks
*"is this synthetic speech?"*. This document records how that detector was chosen and what
it can and cannot be trusted with.

## Selected: AASIST (clovaai), ASVspoof 2019 LA checkpoint

| | |
|---|---|
| Source | https://github.com/clovaai/aasist, commit `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` |
| Paper | Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks", ICASSP 2022 |
| Licence | MIT (code and weights), copied to `backend/app/authn/aasist/LICENSE` |
| Code in this repo | `backend/app/authn/aasist/model.py`, vendored unmodified apart from a header |
| Weights | `AASIST.pth`, 1,281,532 bytes, sha256 `51d2d9cf…a1c0`, fetched by `python -m scripts.fetch_models`, not committed |
| Size | 297,866 parameters |
| Training data | ASVspoof 2019 Logical Access: VCTK studio speech, spoofed with 2019-era TTS and voice conversion systems |
| Authors' reported result | 0.83% EER on the ASVspoof 2019 LA evaluation set (in-domain). **Not reproduced here**, since the dataset isn't reachable from the build environment. |
| Measured runtime (this container, 4 CPU threads) | ~0.33 s per 4-second window; ~770 MB peak process RSS including PyTorch |

### Input format and how Kinvox calls it

- Raw waveform, 16 kHz mono float32, **not normalised and not silence-trimmed**.
- Fixed windows of 64,600 samples (≈4.04 s). Shorter clips are tiled to fill one window, as
  the upstream evaluation does. Longer clips use windows with a 2 s hop, at most 8 windows
  spread evenly across the clip. The score is the mean over windows of softmax P(spoof),
  output index 0. The max window is recorded in the evidence too.
- Windows run one at a time. Running ~23 windows as one batch was killed for exhausting
  14 GB of memory in this container.
- The number is a softmax output, **not a calibrated probability**. It only means something
  relative to thresholds measured on genuine speech (see `calibration.json`).

### Things we measured before wiring it in

- **Silence trimming breaks it.** On 20 genuine LibriSpeech clips, untrimmed audio was
  flagged (score > 0.5) 10% of the time. The same clips after webrtcvad silence trimming were
  flagged 85% of the time. This matches the published finding that ASVspoof 2019 labels
  correlate with leading/trailing silence (Müller et al., "Speech is Silver, Silence is
  Golden", 2021). The engine therefore passes the detector the untrimmed clip, while the
  speaker model gets the trimmed one.
- **Genuine speech often scores high.** Clean genuine enrollment clips scored between 0.00 and
  0.75. That pushes the "cleared" threshold up, and clones fall under it (see
  [EVALUATION.md](EVALUATION.md)).

## Phase 3: detectors that run side by side

`backend/app/authn/antispoof.py` now loads a list of `SpoofDetector`s; each returns a
`SignalEvidence` record (model name, pinned version, SHA-256, score, thresholds, calibration
profile, channel, status, failure reason). `spoof_consensus()` in `engine.py` combines them:
any calibrated detector can flag a clip ("possible AI voice"); a clip only counts as *cleared*
when every detector listed in the profile's `spoof_required` ran and cleared it. A missing or
crashing required detector makes the consensus `unavailable`, which blocks "likely authentic"
but still lets the other detector flag.

Deployed: `aasist` (baseline) and `aasist-l`. **They share training data (ASVspoof 2019 LA),
so they are not independent** and SECURITY_BAR R12 is not met by them. `independent_of` on
each detector records this; the consensus reports `independent_flag` only when two detectors
with disjoint training data agree.

### Candidates researched for a stronger detector

Values marked *reported* come from the papers or repositories and were **not reproduced
here**. "CPU time" is per 4 s window on this container's 4 cores where measured, otherwise an
estimate from parameter count.

| Candidate | Architecture | Size | Training data | Reported evaluation | Cross-dataset evidence | Modern-clone evidence | CPU / GPU time | Licence | Source & hash | Weaknesses | Obtainable here? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **AASIST** (deployed) | RawNet2 sinc front-end + spectro-temporal graph attention | 298K params, 1.3 MB | ASVspoof 2019 LA train | *reported* 0.83% EER on 2019 LA eval | *reported* by others: EER rises to 10–35% on 2021 DF / In-the-Wild | **Measured here**: 2022 YourTTS clone scored 0.67 (clear threshold 0.98); see EVALUATION.md | 0.33 s measured / GPU n/a | MIT | clovaai/aasist@a04c986, sha256 51d2d9cf… | Silence-sensitive; trained on 2019 attacks; degrades on Opus and noise | yes |
| **AASIST-L** (deployed as second detector) | same, narrower | 85K params, 0.4 MB | same | *reported* 0.99% EER 2019 LA | as above | measured alongside AASIST | 0.30 s / n/a | MIT | same repo, sha256 814331d0… | Not independent of AASIST | yes |
| wav2vec 2.0 XLS-R (300M) + AASIST back-end (Tak et al., Odyssey 2022) | SSL front-end fine-tuned with RawBoost augmentation | ~317M params, ~1.2 GB | ASVspoof 2019 LA train (front-end pre-trained on 436k h multilingual speech) | *reported* 0.82% EER 2021 LA, 2.85% EER 2021 DF | *reported* best-in-class generalisation to unseen 2021 DF codecs/attacks; ~7–10% EER on In-the-Wild in follow-up papers | not measured here | est. 3–6 s per window on 4 CPU cores; ~50 ms on a GPU | code MIT; XLS-R weights MIT (fairseq) | fine-tuned checkpoint on Google Drive (blocked); XLS-R on dl.fbaipublicfiles.com (blocked). Hash unknown: **must be recorded on first verified download** | Needs fairseq or a conversion; heavy on CPU; still 2019 training attacks | **no** |
| WavLM-based / XLS-R + SLS or MoE heads (2023–2024 papers) | SSL front-end + newer pooling | 300M+ | ASVspoof 2019 LA (+ augmentation) | *reported* 1–3% EER on 2021 DF, some report ≤ 8% on In-the-Wild | *reported* only | not measured | as above | mixed; weights usually on Hugging Face | blocked | Same training-data limitation | **no** |
| RawNet2 (ASVspoof 2021 DF baseline) | sinc conv + GRU | 25M params | 2019 LA train | *reported* ~22% EER on 2021 DF | poor | not measured | ~0.2 s | MIT | asvspoof.org (blocked) | weak | **no** |
| Fine-tune AASIST on locally generated clones (train fold) | as AASIST | 298K | ASVspoof 2019 LA + YourTTS/FreeVC clones of train-fold speakers | none | would be measured on the unseen-generator final fold | direct | 0.33 s | MIT | local | Risks over-fitting to two generators; would make the held-out question "does it generalise to a third generator", which needs a third generator we do not have | possible, not done (model development is out of Phase 3 scope; the `train` partition is reserved for it) |

Decision: keep AASIST as the baseline, add AASIST-L so the consensus machinery is exercised
by two real models, and mark the SSL-based detector as the Phase 4 upgrade once its artifacts
can be fetched and hashed. The interface is ready for it.

## Phase 4: detector lineage, and why two AASISTs are one vote

Every detector now carries a `Lineage(model_family, representation_family,
training_dataset_family)` (`app/authn/antispoof.py`). Two detectors are *independent* only if
both the representation family and the training-data family differ. The consensus
(`engine.spoof_consensus`) counts `independent_families_ran` and records it in the evidence;
AASIST (`aasist / raw-waveform-sinc / asvspoof2019-la`) and AASIST-L (same) count as one. A
clip "cleared by two detectors" therefore reads, honestly, as cleared by one family twice.

The family that would add an independent vote is a self-supervised-representation detector
(wav2vec 2.0 / XLS-R / WavLM / HuBERT front end with an AASIST or linear back end). Those
weights are only published on Hugging Face Hub and fairseq's file host, both unreachable from
this environment; the entry is **BLOCKED** in docs/OPEN_SOURCE_INTEGRATIONS.md, with the
evaluation criteria (licence, provenance, training data, cross-dataset evidence, size, CPU cost,
memory, preprocessing, reproducibility, unseen-generator generalisation) ready for when a
hash-pinned artifact can be obtained. RawNet2 was rejected for sharing AASIST's lineage;
LFCC-LCNN is a possible harness-only third opinion (different representation, same data).

ASVspoof methodology: EER and min t-DCF (2019 cost model) are re-implemented in
`app/authn/tdcf.py` from the published formulas (the evaluation package has no licence file);
per-attack false acceptance and bona fide false rejection are what the harness already reports
per generator and per condition.

## Phase 5: Kinvox-CM, an SSL detector trained here

The Phase 4 blocker (no SSL-family checkpoint reachable) was resolved differently: WavLM-Large
itself (MIT, from the bshall/knn-vc GitHub release, SHA-256 pinned) is the frozen front end,
and Kinvox trains only a 0.5 M-parameter head on its pooled layer statistics
(`kinvox_ml/models/cm.py`, `SSLHead`). Two small detectors were trained from scratch beside it
for different evidence: RawResNet (learned raw-waveform filters) and LCNN (own LFCC).

| Detector | Lineage (model / representation / training data) | calib-a EER |
|---|---|---|
| SSL head | wavlm-large-frozen+mlp / ssl-wavlm / kinvox-p5 | 5.9 % |
| RawResNet | raw-resnet-se / raw-waveform-learned / kinvox-p5 | 27.5 % |
| LCNN | lcnn-lfcc / spectral-lfcc / kinvox-p5 | 31.7 % |
| AASIST (unchanged) | aasist / raw-waveform-sinc / asvspoof2019-la | see docs/EVALUATION_PHASE5.md |

What was learned:

- The frozen SSL representation is what generalises. On three generator families none of the
  Kinvox-CM detectors saw in training (kNN-VC, Kokoro/StyleTTS2, Kitten) the SSL head accepts
  5.4 %, 0.2 % and 0 % at 5 % bona fide rejection; the from-scratch models accept 53-86 %.
- The small models trained on ~9,400 windows overfit their training families at the first
  epoch. A lower learning rate improved train-val and made unseen-family results worse
  (calib EER 32.7 % to 39.3 %). More data, not more tuning, is what they need.
- Fusion is a monotonic, missing-aware logistic regression (`kinvox_ml/fusion/fuse.py`), never
  an average. It gives the SSL head ~4x the weight of RawResNet; the weak detector still lowers
  worst-family acceptance at the operating point (5.4 % to 4.3 %).
- Noise is the SSL head's weakest channel (16.9 % bona fide rejected at 10-20 dB SNR, against
  3.8 % clean).

Final evaluation (unseen speakers and families, scored once): the fused CM accepted 21.5 % of
ZipVoice (flow matching) and 20.1 % of kNN-VC clones of new speakers, 0.4 % of Pocket TTS and
none of YourTTS, Matcha or Supertonic. Its threshold, set on LibriSpeech + VCTK bona fide, was
too loose for VCTK-only speakers: the detector partly tracks the recording corpus.

Kinvox-CM is a research stack (`backend/kinvox_ml/`) evaluated against its own bar
(docs/KINVOX_CM_SECURITY_BAR.md). It is not wired into the app's decision, and the app's
`likely_authentic` outcome stays disabled.

## Alternatives considered in Phase 2

| Option | Why not then |
|---|---|
| AASIST-L (same repo, 85K params) | Same training data. Measured latency was about the same (0.30 s vs 0.33 s per window), so the smaller model buys nothing on its own. (Phase 3 deploys it anyway as a second consensus input, explicitly non-independent.) |
| RawNet2 / RawGAT-ST baselines | Same training data and weaker reported results than AASIST. |
| wav2vec 2.0 XLS-R front-end + AASIST back-end (Tak et al., Odyssey 2022) and later SSL-based detectors | Reported to generalise much better to unseen attacks and ASVspoof 2021 DF. Costs: ~300M parameters (~1.2 GB), fairseq-era checkpoints hosted on Google Drive / Hugging Face (both blocked by this environment's network policy), and several seconds of CPU per clip. **The recommended Phase 3 upgrade**: the `AntiSpoofDetector` interface is already in place for it. |
| Community "deepfake detector" fine-tunes on Hugging Face | Training data, licensing and evaluation are usually undocumented. Unreachable here anyway. |
| Paid detection APIs | Excluded by requirement. Also sends family audio to a third party. |

## Known limitations (read before trusting a score)

1. **Dated training attacks.** ASVspoof 2019 LA spoofs come from 2019-era systems. Published
   work reports large EER increases on real-world deepfakes for models trained on it (Müller
   et al., "Does Audio Deepfake Detection Generalize?", Interspeech 2022). Modern zero-shot
   cloning (XTTS, F5-TTS, commercial services) is unseen by this model. We have **no
   measurements** against such clones.
2. **Channel shift.** Trained on clean studio audio. Phone codecs, compression and noise move
   genuine speech scores, so thresholds are calibrated per channel profile and flagging is
   only enabled where genuine speech was measured.
3. **No replay training.** The LA track contains no replayed recordings. A real recording
   played through a speaker is outside what this model was built to detect (see
   THREAT_MODEL.md).
4. **Adversarial robustness untested.** Small, deliberately crafted perturbations are known to
   fool detectors of this kind. Kinvox limits how often one family member can query one
   voiceprint, which slows but does not prevent offline tuning against the public model.
5. **Clone resistance is not validated.** Kinvox therefore never reports "likely authentic"
   on the basis of this detector until `calibration.json` records measured clone resistance
   for the channel (≥ 50 realistic clone clips, with the 95% upper bound of clones clearing
   the check at 5% or below).

## Replacing the detector

Implement `AntiSpoofDetector` (`name`, `available`, `score(wav16k) -> SpoofResult`) in
`backend/app/authn/antispoof.py` and select it in `load_detector`. Then re-run
`scripts/eval_matching.py --write-calibration`, because thresholds are specific to a model
and are keyed to it through the evidence's `models` field.
