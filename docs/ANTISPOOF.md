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

## Alternatives considered

| Option | Why not now |
|---|---|
| AASIST-L (same repo, 85K params) | Same training data. Measured latency was about the same (0.30 s vs 0.33 s per window), so the smaller model buys nothing. |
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
