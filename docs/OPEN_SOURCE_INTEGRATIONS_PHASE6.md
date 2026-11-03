# Phase 6 open-source investigation (receipts)

Rule: before any paid product, hosted API, proprietary detector, paid dataset or paid compute,
determine whether the capability can be built in-house from open material. Nothing paid is used
by Kinvox in Phase 6; no money was spent.

Availability classes (never collapsed into one "blocked"):

| Code | Meaning |
|---|---|
| OK | obtained and used |
| ARCH-UNAVAILABLE | no public architecture / code |
| CKPT-UNAVAILABLE | code public, pretrained weights not reachable from this environment (host blocked) |
| DATA-UNAVAILABLE | training data not reachable |
| COMPUTE-INSUFFICIENT | feasible in principle, not on a 4-core CPU without a GPU |
| INTEGRATION-HARD | reachable but needs work disproportionate to its value here |
| LICENCE-BLOCKED | reachable, but its licence rules out the intended use |

## Network receipts (probed 2026-09-25 from this environment)

HTTP status of a 1 KB range request (`000` = no response through the egress proxy):

| Host | Status | Consequence |
|---|---|---|
| github.com release assets, raw.githubusercontent.com, media.githubusercontent.com (LFS) | 206 | GitHub-hosted weights and datasets are usable |
| storage.googleapis.com/download.tensorflow.org | 206 | Speech Commands v0.02 reachable |
| lab41openaudiocorpus.s3.amazonaws.com (VOiCES) | 206 / 200 listing | VOiCES reachable (~34 MB/s streaming measured; one stream stalled and was restarted) |
| pypi.org | 200 | onnxruntime, onnx, coremltools, executorch, ai-edge-litert, openvino, torchao, llama-cpp-python installable |
| huggingface.co, hf-mirror.com, cdn-lfs.huggingface.co, datasets-server | 000 | every HF-hosted model/dataset: CKPT-UNAVAILABLE / DATA-UNAVAILABLE |
| dl.fbaipublicfiles.com (fairseq) | 000 | wav2vec 2.0 / XLS-R / HuBERT fairseq checkpoints: CKPT-UNAVAILABLE |
| openaipublic.azureedge.net (Whisper .pt) | 000 | PyTorch Whisper weights unreachable; sherpa-onnx ONNX exports (GitHub) used instead |
| storage.googleapis.com/tfhub-modules (TRILLsson, FRILL, YAMNet) | 403 | CKPT-UNAVAILABLE |
| openslr.org and its us/eu/cn mirrors | 000 | LibriSpeech/LibriTTS/MUSAN/RIRS: DATA-UNAVAILABLE (LibriSpeech subset from Phase 2 and VOiCES source audio used instead) |
| zenodo.org, figshare.com, osf.io, kaggle.com, archive.org, gitlab.com, sourceforge.net | 000 / 403 | ASVspoof 2019/2021/5, WaveFake, In-the-Wild mirrors, FoR, RAVDESS, L2-ARCTIC: DATA-UNAVAILABLE |
| owncloud.fraunhofer.de (In-the-Wild deepfake set) | 000 | DATA-UNAVAILABLE |
| upload.wikimedia.org, commons.wikimedia.org (Lingua Libre) | 000 | DATA-UNAVAILABLE |
| repository.voxforge1.org | 403 | DATA-UNAVAILABLE |
| accent.gmu.edu, linguistics.ucsb.edu (Santa Barbara corpus) | 000 | DATA-UNAVAILABLE |
| myshell-public-repo-hosting.s3.amazonaws.com (OpenVoice) | 403 | CKPT-UNAVAILABLE |
| paddlespeech.bj.bcebos.com / cdn.bcebos.com | 000 | CKPT-UNAVAILABLE |
| dns4public.blob.core.windows.net (DNS Challenge) | 000 | DATA-UNAVAILABLE |
| media.xiph.org (LPCNet, Opus DNN models) | 000 | CKPT-UNAVAILABLE |
| modelscope.cn, api.ngc.nvidia.com | 000 | CKPT-UNAVAILABLE |

## Genuine speech corpora

| Corpus | Source / commit | Licence (data) | Speakers used | Domain | Class | Role in Phase 6 |
|---|---|---|---|---|---|---|
| VCTK (56-speaker subset) | microsoft/MS-SNSD `fe61c4b` | CC BY 4.0 | 56 | studio read | OK | train / calib (Phase 5 FINAL speakers excluded from Phase 6 FINAL) |
| LibriSpeech (subset) | Phase 2 `eval_data` | CC BY 4.0 | 261 | audiobook read | OK | train / calib |
| Speech Commands v0.02 | storage.googleapis.com/download.tensorflow.org | CC BY 4.0 | 250 of 2,618 (>=100 clips each) | volunteers' own phones and laptops, browser capture; 1 s words concatenated into 3-5 s utterances | OK | train / calib (device diversity) |
| AudioMNIST | soerenab/AudioMNIST `630d7da` | MIT | 60 | spoken digits, one office microphone, many accents and ages 22-61 | OK | train / calib (digit strings) |
| Free Spoken Digit Dataset | Jakobovski/free-spoken-digit-dataset `26eb9aa` | CC BY-SA 4.0 | 6 | 8 kHz digits | OK | train (telephone-band genuine) |
| CREMA-D | CheyneyComputerScience/CREMA-D `1658cd3` (Git LFS) | ODbL 1.0 / DbCL 1.0 | 91 actors, ages 20-74 | acted emotional sentences | OK | **Phase 6 FINAL genuine domain** (never in development) |
| EARS | facebookresearch/ears_dataset release `dataset` (per-speaker zips read by HTTP range) | CC BY-NC 4.0 | up to 107 | anechoic studio, **spontaneous freeform speech** + read sentences | OK, evaluation only | **Phase 6 FINAL genuine domain** (non-commercial: never training) |
| VOiCES devkit | lab41openaudiocorpus S3 | CC BY 4.0 | LibriSpeech source speakers | LibriSpeech played through a loudspeaker in 4 real rooms, 12 microphones; measured room responses; distractor noise | OK (partial extraction) | **physical replay of genuine speech** (third-party), real RIRs and noise for augmentation |
| Switchboard, Fisher, CallHome, TIMIT | LDC | paid licence | – | real telephone conversation | not pursued (paid) | – |
| Common Voice, People's Speech, MINDS-14 (banking IVR calls), AMI (meetings, far-field) | Hugging Face / Mozilla portal / Edinburgh | CC0 / CC BY | – | – | DATA-UNAVAILABLE (host) | – |
| MUSAN, RIRS_NOISES | openslr | CC BY / Apache | – | – | DATA-UNAVAILABLE (host); replaced by VOiCES RIRs and noise | – |

**No real PSTN/cellular call recording was obtainable** without a paid LDC licence or an
unreachable host. Phone conditions are therefore produced with real telephone codecs
(below) on top of real microphones and real rooms, and the documents call them "simulated
telephone channel", never "real calls".

## Telephone and channel tooling

ffmpeg 6.1.1 (Ubuntu build) encoders available: G.711 mu-law and A-law, G.722 (wideband
VoIP/HD voice), G.726 ADPCM, G.723.1, GSM full rate (libgsm), Codec2, Speex, Opus, AAC, MP3.
AMR-NB/AMR-WB (the dominant mobile codecs) decode only: INTEGRATION-HARD (would need
opencore-amr encoders compiled in); EVS: not available. DAC neural codec (descript-audio-codec
0.0.1/0.0.5, MIT) is used as a "neural codec round trip" condition for both classes.

## Generators

Checked: GitHub release asset reachable (206) or README links inspected on raw.githubusercontent.com.

| Project | Release / commit | Code licence | Weights licence | Architecture family | Weights reachable | Class | Use |
|---|---|---|---|---|---|---|---|
| Coqui TTS model zoo (idiap fork 0.27.5 `.models.json`) | GitHub releases | MPL-2.0 | per model (see provenance) | Tacotron2-DDC/DCA (AR attention), Glow-TTS (flow), SpeedySpeech / FastPitch (non-AR), Overflow / Neural-HMM (neural HMM), Capacitron (VAE Tacotron), VITS in 30+ languages; vocoders HiFi-GAN, MelGAN, WaveGrad (diffusion), UnivNet, Parallel WaveGAN | yes (GitHub) | OK | non-cloning curriculum, held-out families |
| Coqui XTTS v1/v2, Bark, OpenVoice v1/v2 (Coqui entries) | Hugging Face | – | CPML / MIT | GPT codec LM / tone-colour VC | no | CKPT-UNAVAILABLE | – |
| YourTTS | Coqui GitHub release | MPL-2.0 | CC BY-NC-ND 4.0 | VITS zero-shot | yes | LICENCE-BLOCKED for commercial training | non-commercial research ablation only |
| FreeVC | Coqui GitHub release | MIT | MIT | SSL-bottleneck VC | yes | OK | cloning curriculum |
| kNN-VC | bshall/knn-vc `c616845`, v0.1 | MIT | MIT | retrieval VC | yes | OK | cloning curriculum |
| Soft-VC | bshall/soft-vc | MIT | MIT | HuBERT-soft VC (any-to-one) | yes | OK | curriculum |
| Urhythmic | bshall/urhythmic v0.1 | MIT | MIT | unit + rhythm VC (any-to-one) | yes | OK | curriculum candidate |
| Tortoise v2 | Coqui GitHub release | Apache-2.0 | Apache-2.0 | AR transformer + diffusion | yes | OK | cloning curriculum |
| ZipVoice (distill) | k2-fsa/ZipVoice `2f7326f`, sherpa-onnx release | Apache-2.0 | not stated; Emilia (CC BY-NC) training data | flow matching, zero-shot | yes | commercial status UNKNOWN | Phase 5 FINAL, now development; non-commercial research track only |
| Pocket TTS (ONNX) | sherpa-onnx release | – | CC BY-NC 4.0 | continuous-latent AR LM | yes | LICENCE-BLOCKED for commercial training | development evaluation only |
| Supertonic 3 | sherpa-onnx release | MIT | OpenRAIL-M | flow matching | yes | commercial status UNKNOWN | development evaluation only |
| Kokoro v0.19 / multi-lang v1.0 | sherpa-onnx release | Apache-2.0 | Apache-2.0 | StyleTTS2 | yes | OK | curriculum |
| Kitten nano/mini | sherpa-onnx release | Apache-2.0 | Apache-2.0 | small TTS (undocumented) | yes | OK | curriculum |
| Matcha (LJ, zh, zh-en) | sherpa-onnx release | Apache-2.0 | Apache-2.0 | flow matching | yes | OK | curriculum |
| Piper voices | sherpa-onnx release | MIT | per voice: lessac research-only, ryan CC BY-NC-SA, others unstated | VITS | yes | mixed | only commercial-safe voices in commercial training |
| IMS-Toucan | DigitalPhonetics/IMS-Toucan tag v3.0 `53742f8` (inference code exported from the tag; HEAD `3cc2094` loads weights from Hugging Face only) | Apache-2.0 | Apache-2.0 | conformer + conditional flow-matching post-net + HiFi-GAN-type vocoder; WGAN speaker-embedding sampler | yes: release v3.0 assets ToucanTTS_Meta.pt (sha256 a875446c…), Vocoder.pt (1e3e4b03…), embedding_gan.pt (d8e9cdad…); the v3.1 asset names 404 | zero-shot cloning needs SpeechBrain ECAPA from Hugging Face: CKPT-UNAVAILABLE. Integrated offline in `p6/toucan6.py`: no ECAPA, no AudioSeal watermark (weights on dl.fbaipublicfiles, unreachable; an attacker would not apply it), `transphone` stubbed (English uses espeak-ng). Loaded and phonemised before the freeze; no audio synthesised before it | held-out FINAL family: GAN voices (non-cloning) and voice search against a Resemblyzer oracle (cloning-by-search) |
| DAC (Descript audio codec) | descriptinc/descript-audio-codec 0.0.1 / 0.0.5 | MIT | MIT | neural audio codec | yes | OK | neural-codec channel for both classes |
| F5-TTS, CosyVoice 1/2/3, Chatterbox, Seed-VC, GPT-SoVITS, OpenVoice, StyleTTS2-LibriTTS, VoiceCraft, Fish-Speech, SV2TTS (Real-Time-Voice-Cloning), HierSpeech++, VALL-E X, MaskGCT, Vevo | GitHub READMEs inspected | mostly MIT/Apache | varies | flow matching DiT, codec LM, VC, diffusion | Hugging Face / Google Drive / ModelScope only | CKPT-UNAVAILABLE (host) | not used; architectures are public, so a GPU phase could train or fetch them |
| AGAIN-VC, QuickVC, AdaIN-VC, VQMIVC, FragmentVC | GitHub READMEs | MIT | – | one-shot VC | Google Drive / HF / none | CKPT-UNAVAILABLE | – |
| PaddleSpeech voice cloning, ERNIE-SAT | Baidu BOS | Apache-2.0 | Apache-2.0 | GE2E + FastSpeech2 / Tacotron2 | no | CKPT-UNAVAILABLE | – |

Held-out cloning families are the scarce resource: every modern zero-shot cloner newer than the
ones already used is Hugging Face-hosted. This is recorded as a limitation of the Phase 6 final
set (docs/KINVOX_CM_SECURITY_BAR_PHASE6.md), not hidden.

## SSL / representation backbones (countermeasure challengers)

| Backbone | Source | Licence | Params | Reachable | Class | Use |
|---|---|---|---|---|---|---|
| WavLM-Large | bshall/knn-vc v0.1 release | MIT | 316 M | yes | OK | Phase 5 champion backbone, re-evaluated |
| HuBERT-Base (inside hubert-soft checkpoint) | bshall/hubert v0.1 release | MIT | 95 M | yes | OK | smaller SSL challenger |
| Whisper base.en / tiny.en encoder (ONNX) | sherpa-onnx release | MIT (OpenAI) / Apache-2.0 export | 20 M / 8 M encoder | yes | OK | supervised-ASR representation challenger (mobile-sized) |
| WavLM-Base+, wav2vec 2.0, XLS-R, DistilHuBERT, mHuBERT, data2vec | Hugging Face / fairseq | MIT / Apache | 24-316 M | no | CKPT-UNAVAILABLE | – |
| TRILLsson / FRILL (mobile paralinguistic) | TF Hub GCS | Apache-2.0 | 3-100 M | 403 | CKPT-UNAVAILABLE | – |
| Fine-tuning WavLM-Large end to end | – | – | 316 M | – | COMPUTE-INSUFFICIENT on CPU; last-layers/adapter variants evaluated instead | see EVALUATION_PHASE6 |

## Speaker verification

| Model | Source | Licence | Class | Use |
|---|---|---|---|---|
| TitaNet-large (NeMo, ONNX) | sherpa-onnx release | CC BY 4.0 | OK | Phase 5 speaker model |
| WeSpeaker CAM++ (VoxCeleb) | sherpa-onnx release `speaker-recongition-models` | Apache-2.0 code; VoxCeleb audio rights unclear | OK, commercial status unknown | challenger |
| 3D-Speaker ERes2Net / CAM++ (zh) | sherpa-onnx release | Apache-2.0 | OK | not relevant (Mandarin-trained) |
| Resemblyzer | resemble-ai | Apache-2.0 | OK | baseline |
| SpeechBrain ECAPA | Hugging Face | Apache-2.0 | CKPT-UNAVAILABLE | – |

## Mobile / on-device runtimes

| Runtime | Source | Licence | Class | Use |
|---|---|---|---|---|
| ONNX Runtime (incl. mobile builds) 1.30 | PyPI | MIT | OK | CPU latency and int8 quantisation benchmarks |
| sherpa-onnx 1.13.8 | PyPI / GitHub | Apache-2.0 | OK | already runs TitaNet/Whisper on iOS and Android |
| Core ML Tools 9.0 | PyPI | BSD-3-Clause | OK (conversion only; no Apple hardware here) | Core ML feasibility |
| ExecuTorch 1.5.1 | PyPI | BSD | OK | export feasibility |
| LiteRT (ai-edge-litert) 2.2 | PyPI | Apache-2.0 | OK | not needed if ONNX suffices |
| OpenVINO | PyPI | Apache-2.0 | OK | not mobile; skipped |
| llama.cpp / llama-cpp-python | PyPI / GitHub | MIT | OK | relevant only to the future local agent council, not to detection |

## Local language agents (interface only in Phase 6)

SmolLM2 (Apache-2.0) and Gemma (Gemma terms of use) weights are Hugging Face-hosted:
CKPT-UNAVAILABLE here. Phase 6 defines only the structured evidence interface
(`kinvox_ml/p6/evidence_schema.py`); no LLM is in any decision path and no cloud LLM is used.

## Paid options considered and not used

Commercial deepfake-detection APIs, paid phone-call corpora (LDC Switchboard/Fisher),
paid GPU time. None was needed to complete the Phase 6 protocol; where a GPU would change the
answer (WavLM fine-tuning, training the Hugging Face-only cloners locally) it is stated as a
Phase 7 option with an estimate, not purchased.

## Licensing cleanup: the YourTTS question

- **Upstream licence.** The YourTTS checkpoint distributed by Coqui
  (`tts_models/multilingual/multi-dataset/your_tts`) is **CC BY-NC-ND 4.0** (Coqui
  `.models.json` licence field; model card). The code is MPL-2.0.
- **Restrictions.** NC: the Licensed Material may not be used "primarily intended for or
  directed towards commercial advantage". ND: adapted material may not be shared.
- **Do generated outputs inherit it?** CC licences do not say. Whether synthesised audio is
  "Adapted Material" is legally unsettled. But the question does not need to be settled: running
  the model *in order to build training data for a commercial detector* is itself a use of the
  Licensed Material directed towards commercial advantage, which NC prohibits whatever the status
  of the outputs.
- **Conclusion.** Meaningful uncertainty remains and the conservative reading forbids it, so
  YourTTS output is `COMMERCIAL_SAFE = false`. Phase 6 builds a clean replacement: the commercial
  training set contains no YourTTS, Pocket TTS, ZipVoice, Supertonic, Piper-lessac or
  Piper-ryan audio (all `false` or `unknown` in `kinvox_ml/p6/provenance.py`). Experiments that
  include them are labelled "research (non-commercial)" and are never the commercial candidate.
- **The same reasoning** puts Pocket TTS (CC BY-NC) at `false`, ZipVoice at `unknown` (weights
  without a licence file, trained on CC BY-NC Emilia), Supertonic at `unknown` (OpenRAIL-M use
  restrictions), Capacitron at `unknown` (Blizzard 2013 research data), EARS at `false`
  (evaluation only).

These are engineering judgements from the licence texts, not legal advice. Every source's
reason is in `kinvox_ml/p6/provenance.py` so counsel can review it line by line.

## Methodology audit additions (held-out cloners, replay corpora)

The full receipts are in `docs/eval/phase6/METHODOLOGY_AUDIT.md`.

| Item | Repo / commit | Code licence | Weights licence | Architecture | Weights | Training code | From scratch | Fine-tune | Compute | Mobile | Reused | Limitations | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VQMIVC | Wendison/VQMIVC tag v0.0 `a47d293` | MIT | MIT, trained on VCTK (CC BY 4.0) | VQ-CPC content encoder, log-F0 encoder, speaker encoder, MI disentanglement; ParallelWaveGAN (vendored, MIT) | GitHub release v0.0 (model c61ee7a2…, vocoder ee25e084…) | yes | CPU-infeasible (VCTK, days of GPU) | not needed | ~1 s CPU per utterance | n/a (attack) | wrapper `p6/vqmivc6.py`; SciPy `kaiser` shim and keyword `librosa.filters.mel` (no third-party edits) | identity transfer not demonstrated (Resemblyzer 5/8, gain 0.07) | FINAL diagnostic only |
| TriAAN-VC | winddori2002/TriAAN-VC v1.0 | MIT | MIT, VCTK + CPC on LibriSpeech | CPC features, triple adaptive attention normalisation, ParallelWaveGAN | GitHub release v1.0 (model-cpc-split.pth 798 MB, cpc.pt, vocoder.pkl) | yes | no | not needed | CPU inference | n/a | pending | about 1 GB of disk | candidate held-out cloner, check pending |
| FragmentVC / S2VC | yistLin/FragmentVC, howard1337/S2VC | MIT | MIT | wav2vec 2.0 + attention fragment fusion | GitHub releases, but fairseq wav2vec_small.pt is on dl.fbaipublicfiles and download.pytorch.org (both blocked) | yes | no | — | — | — | — | dependency CKPT-UNAVAILABLE | rejected (dependency unreachable) |
| QuickVC, DDDM-VC, control-vc, AGAIN-VC | respective GitHub repos | MIT | MIT | various | Google Drive | yes | no | — | — | — | — | CKPT-UNAVAILABLE | rejected (host unreachable) |
| AdaIN-VC | jjery2243542/adaptive_voice_conversion | Apache-2.0 | — | AdaIN autoencoder | speech.ee.ntu.edu.tw (403) | yes | no | — | — | — | — | CKPT-UNAVAILABLE | rejected |
| ReplayDF / EchoFake / ASVspoof 2017 v2 / ASVspoof 2021 PA | datasets | — | NC research / ODC-By | physical replay corpora | Hugging Face / DataShare / Zenodo | — | — | — | — | — | — | hosts unreachable | not obtained; P1/P2 need an owner-run collection |
