# Kinvox OSS audit: anti-spoofing, SASV and voice-conversion/TTS repositories

Audit date: 2026-09-25. Read-only inspection of local shallow clones under `/home/user/oss`; nothing was downloaded, installed or run. All statements are based on files in the clones. "not stated" means the repository does not say. Licences were never inferred.

Network context: Hugging Face, Zenodo, dl.fbaipublicfiles.com, download.pytorch.org, Google Drive and asvspoof.org are **blocked**. GitHub release assets and PyPI are **reachable**.

## Summary table

| Repo | Commit (HEAD) | Code licence (LICENSE file) | Weights host | Reusable? | Verdict |
|---|---|---|---|---|---|
| Yaselley/deepfense-framework | `a00e76b3fe5bcdb867dfeaa7e139bf9bd4dc69a4` | Apache-2.0 | HF (`huggingface.co/DeepFense`), blocked; SSL backbones HF or fbaipublicfiles, blocked | Yes (pip dependency) | Use as an external pip dependency (`deepfense==0.2.2`) with local checkpoints. The `wavlm` "unil" and `wav2vec2`/`hubert` "fairseq" sources work offline. |
| asvspoof-challenge/asvspoof5 | `fe23d3053a0889b305d98c9e4cadf418c213d972` | **No top-level LICENSE.** Baseline-AASIST: MIT (NAVER). `a_dcf.py`: MIT (shimhz). Tool-score-fusion: Apache-2.0 (Xin Wang, in its README). Baseline-RawNet2 and the rest of evaluation-package: not stated | AASIST `best.pth` is in the git tree (reachable). No other weights | Partly | Vendor `a_dcf.py`, the AASIST model and the fusion tool with their notices. Reimplement the EER/minDCF/t-DCF/t-EER code, or keep it external, because it has no licence. |
| sasv-challenge/SASV2_Baseline | `032f2e82b2de84a97cedcfc06122cb862a98f3ff` | MIT (2023 sasv-challenge) | Google Drive only (blocked) | Code yes, weights no | Model definitions are reusable under MIT, with the WeNet-derived files under Apache-2.0. The pretrained weights cannot be obtained here. |
| TakHemlata/SSL_Anti-spoofing | `4acaa61dcef5f7610f43aa4d0b29c4559b970cd2` | MIT (2022 Hemlata). Bundled fairseq snapshot: MIT (Facebook) | CM: Google Drive (blocked). XLS-R: fairseq / fbaipublicfiles (blocked) | Code yes | Reuse the AASIST backend and RawBoost. Replace the `fairseq` dependency with DeepFense's `fairseq_local` loader. |
| eurecom-asp/rawnet2-antispoofing | `e259c539afd0252028b2d7d273db567f7f2d9a0f` | MIT (2021 eurecom-asp) | No pretrained weights | Yes (SincConv/RawNet2) | Reference only. The ASVspoof 2021 / 2024 versions supersede it. |
| nii-yamagishilab/project-NN-Pytorch-scripts | `b529705b65588d62db17b56f98636ee734ff725e` | BSD-3-Clause (2022 Xin Wang, NII). **`sandbox/eval_asvspoof.py` is partly CC BY-NC-SA 4.0** | Zenodo (blocked). SSL: fbaipublicfiles (blocked) | Yes, except the CC BY-NC-SA part | Vendor `LFCC`/`LFB`/`Spectrogram` front ends and `MaxFeatureMap2D` with the BSD-3 notice. Do **not** vendor the t-DCF functions. |
| bshall/knn-vc | `c616845c4e309e24d5927f15adbdf277a3d65358` | MIT (2023 Stellenbosch Univ.). `wavlm/*.py` headers: MIT (Microsoft) | **GitHub releases v0.1** (reachable) | Yes | This is the best offline source for WavLM-Large. Vendor `wavlm/WavLM.py` and `wavlm/modules.py`. |
| bshall/hubert | `c01819f21aa07393b213189094e85adbf5fbb8d7` | MIT (2021 B. van Niekerk) | **GitHub releases v0.2** (reachable) | Yes | Use for HuBERT-Soft/Discrete as an attack generator. |
| bshall/acoustic-model | `803686138ac5bf8ae3925b63cdb8a195de11681a` | MIT (2021 B. van Niekerk) | **GitHub releases v0.1** (reachable) | Yes | Soft-VC acoustic model for attack generation. |
| bshall/hifigan | `49c16c935cea45ba4073811de974d9ae277c3bc9` | MIT (2021 B. van Niekerk) | **GitHub releases v0.1** (reachable) | Yes | Soft-VC vocoder for attack generation. |
| k2-fsa/ZipVoice | `2f7326fbfe999a3ad179e3f1af82a424d4a62819` | Apache-2.0 | HF `k2-fsa/ZipVoice` and `charactr/vocos-mel-24khz` (blocked) | Code yes | Zero-shot TTS attack generator. Weights are unobtainable here, and their licence is not stated in the repo. |
| clovaai/aasist (known) | `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` (2022-01-18) | MIT (NAVER) | in repo | Yes | Already audited |
| asvspoof-challenge/2021 (known) | `9b33f5eca887bd3bf629e3fb79428cd9bb7ac972` (2023-04-13) | no LICENSE file; eval notebook and CQCC code say CC BY-NC-SA 4.0 | n/a | Limited | Already audited |

Cross-cutting finding: the ASVspoof t-DCF Python code (`obtain_asv_error_rates`, `compute_det_curve`, `compute_eer`, `compute_tDCF`) comes from asvspoof.org. NII's copy (`nii/sandbox/eval_asvspoof.py`) states: "All functions before tDCF_wrapper are licensed by Creative Commons ... Attribution-NonCommercial-ShareAlike 4.0". The asvspoof 2021 eval notebook carries the same notice. Copies from the same lineage appear without any licence header in `rawnet2-antispoofing/tDCF_python/eval_metrics.py`, `SSL_Anti-spoofing/eval_metric_LA.py` and `asvspoof5/evaluation-package/calculate_modules.py` (`compute_tDCF`, `compute_tDCF_legacy`). **Kinvox should write its own EER/t-DCF implementation from the published formulas rather than copy any of these.** DeepFense's metric code (Apache-2.0 per the package, with a comment citing the asvspoof5 evaluation-package) is a cleaner option to depend on externally.

---

## 1. DeepFense (`/home/user/oss/deepfense-framework`)

- **URL:** https://github.com/Yaselley/deepfense-framework
- **Commit:** `a00e76b3fe5bcdb867dfeaa7e139bf9bd4dc69a4`. Last commit 2026-06-17 01:48:13 +0200.
- **Code licence:** `LICENSE` begins "Apache License / Version 2.0, January 2004". `pyproject.toml`: `license = {text = "Apache-2.0"}`, `version = "0.2.2"` (matches PyPI 0.2.2). README: "Apache 2.0".
- Vendored third-party code:
  - `deepfense/models/modules/wavlm/{wavlm.py,modules.py}`: "Copyright (c) 2021 Microsoft, Licensed under The MIT License".
  - `models/losses/a_softmax.py`: "copied from https://github.com/Joyako/SphereFace-pytorch" (licence not stated).
  - `models/backends/tcm.py` and `models/modules/conformer/conformer.py`: adapted from `ductuantruong/tcm_add` (licence not stated).
  - `data/transforms/RawBoost/`: RawBoost by Tak et al. (no header).
  - `deepfense/models/modules/fairseq_local/`: "Minimal, self-contained reimplementation of the fairseq Wav2Vec2 / HuBERT" (no header).
- **Model/weights licence:** not stated. README: "455+ pretrained models and 12 datasets at huggingface.co/DeepFense". **Data licence:** not stated. The package ships Parquet metadata for many corpora under `deepfense/config/parquets/**` (ASVspoof19/21/5, ADD22/23, MLAAD, ITW, etc.). These are file lists and labels, not audio.
- **Architecture(s):**
  - Frontends: `wav2vec2`, `wavlm`, `hubert`, `mert`, `eat`, `aut_qwen`. There is **no LFCC or spectrogram frontend**; `frontends/__init__.py` has a commented-out `# from .mel_spec import MelSpectrogram # If implemented`.
  - Backends: `AASIST`, `Nes2Net`, `TCM` (Conformer), `ECAPA_TDNN`, `RawNet2`, `MLP`, `Pool`.
- **Training pipeline:**
  - Entry points: `train.py` and `test.py` at the repo root, and the CLI `deepfense` (`deepfense.cli.main:cli` with `train`, `test`, `list`, `download`).
  - Config: OmegaConf YAML (`deepfense/config/train.yaml`, `config/examples/*.yaml`) plus a string-keyed registry.
  - Losses: `CrossEntropy`, `AMSoftmax`, `OCSoftmax`, `ASoftmax`, weighted multi-loss.
  - Augmentations: `rawboost`, `rir`, `codec` (torchaudio `AudioEffector`, mu-law / g722), `add_noise`, `add_babble`, `speed_perturb`, `drop_freq`, `drop_chunk`, `do_clip`, `morph`, `simple_aug`, `augmentation_pipeline`, `pad`, `load_audio`. `config/augmentations/rir.csv` contains absolute paths from the author's cluster (`/netscratch/yelkheir/...`), so it must be regenerated.
  - Metrics: `EER`, `EER_CI`, `minDCF`, `actDCF`, `CLLR`, `ACC`, `F1_SCORE`.
  - DDP via torchrun with the NCCL backend. W&B is optional.
- **Dependencies:** `torch>=2.1.0,<=2.9`, `torchaudio>=2.1.0,<=2.9`, `torchvision>=0.12.0,<=0.23`, `numpy>=1.24,<2.2`, `pandas>=2.0,<3.0`, `scipy>=1.9,<1.16`, `scikit-learn>=1.2,<1.8`, `librosa>=0.10,<0.12`, `transformers>=4.50,<5.0`, `huggingface_hub>=0.20`, `omegaconf>=2.0.6`, `wandb>=0.12,<1.0`, `timm`, `einops`, `seaborn`, `matplotlib`, `pyarrow`, `pydub`, `soxr`, `safetensors`, `click`. Python >= 3.10. `requirements.txt` pins `torch<2.9`, which differs from the `<=2.9` in `pyproject`.
- **Weights hosts:**
  - `deepfense/hub.py` uses `hf_hub_download` against `HF_ORG = "DeepFense"` (blocked).
  - `deepfense/models/pretrained/get_ckpts.sh`: `wget https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt` (blocked).
  - The default config uses `facebook/wav2vec2-xls-r-300m` (HF, blocked).
  - Frontend defaults: EAT `worstchan/EAT-large_epoch20_pretrain`, MERT `m-a-p/MERT-v1-330M`, AuT `Atotti/Qwen3-Omni-AudioTransformer` (all HF).
- **Training from scratch:** feasible. `StandardDataset` expects Parquet files with `path` and `label` columns plus a `label_map` (default `{"bonafide": 1, "spoof": 0}`) and an optional `root_dir`. Any corpus works after conversion to Parquet. Generator scripts for ASVspoof19/21/5 protocols are in `config/parquets/`.
- **Hardware:**
  - The default config sets `device: "cuda"`, and `cli/commands/train.py` does `detector.to(cfg.training.get("device", "cuda"))`. The device is configurable, so CPU is possible.
  - DDP is hard-wired to `nccl` and `torch.cuda.set_device`.
  - Default batch sizes are 10 (train) and 1 (val). The trainer default is 64600 samples (~4 s).
- **Model size:** not stated. It is dominated by the SSL frontend (e.g. XLS-R 300M).
- **Maintenance:** active (2026-06-17).
- **Relevance to Kinvox:** high. It is a ready-made modular CM training and evaluation framework under Apache-2.0.
- **Reusable modules:** see the import paths below.
- **Legal:** Apache-2.0 code. Individual vendored files have MIT or unstated upstream licences (see above). DeepFense HF model weights: licence not stated in the repo.
- **Incorporate vs external:** use as an **external pip dependency**. Do not vendor files whose upstream licence is unstated (`a_softmax.py`, `tcm.py`, `conformer.py`).

### Special question 1: DeepFense interfaces and import paths

The registries are in `deepfense.utils.registry`:

- `DETECTOR_REGISTRY`, `FRONTEND_REGISTRY`, `BACKEND_REGISTRY`, `LOSS_REGISTRY`, `DATASET_REGISTRY`, `TRANSFORM_REGISTRY`, `TRAINER_REGISTRY`, `OPTIMIZER_REGISTRY`, `SCHEDULER_REGISTRY`, `METRIC_REGISTRY`.
- Helpers: `register_*`, `build_detector`, `build_frontend`, `build_backend`, `build_loss`, `build_dataset`, `build_transform`, `build_transforms_pipeline`, `build_trainer`, `build_optimizer`, `get_optimizer`, `build_scheduler`, `get_scheduler`, `build_metric`.

| Interface | Import path | Registered names |
|---|---|---|
| Frontend ABC | `deepfense.models.base_model.BaseFrontend` (`forward(x[B,T]) -> [B,T',C]`, `output_dim`) | `wav2vec2` (`deepfense.models.frontends.wav2vec2.Wav2VecWrapper`), `wavlm` (`...frontends.wavlm.WavLMWrapper`), `hubert` (`...frontends.hubert.HubertWrapper`), `mert` (`...frontends.mert.MERTWrapper`), `eat` (`...frontends.eat.EATWrapper`), `aut_qwen` (`...frontends.aut_qwen.AuTWrapper`) |
| Backend ABC | `deepfense.models.base_model.BaseBackend` | `AASIST` (`deepfense.models.backends.aasist.AASIST`), `Nes2Net`, `TCM` (`tcm.TCM_Conformer`), `ECAPA_TDNN`, `RawNet2` (`rawnet.RawNet2`), `MLP`, `Pool` |
| Loss ABC | `deepfense.models.base_model.BaseLoss` (`forward(emb, targets)`, `get_score`, `get_logits`) | `CrossEntropy`, `AMSoftmax`, `OCSoftmax`, `ASoftmax` (`deepfense.models.losses.*`) |
| Detector | `deepfense.models.detector.ModularDetector`, **registered as `"StandardDetector"`** | Returns a dict with `embeddings`, `scores`, `probs`. `docs/06_library_usage.md` calls `build_detector("ModularDetector", ...)`, which does not match the registry key and would raise `KeyError`. |
| Dataset adapter | `deepfense.data.base_dataset.BaseDataset`, `deepfense.data.detection_dataset.StandardDataset` (`"StandardDataset"`), `deepfense.data.data_utils.build_dataloader`, `collate_fn` | Parquet `path`/`label` |
| Augmentations / transforms | `deepfense.data.transforms.transforms` (`load_audio`, `pad`), `deepfense.data.transforms.augmentations` (see list above), `deepfense.data.transforms.RawBoost` | |
| Trainer | `deepfense.training.base_trainer.BaseTrainer`, `deepfense.training.standard_trainer.StandardTrainer` (`"StandardTrainer"`) | Optimizers `adam`, `adamw`, `sgd`. Schedulers `step_lr`, `cosine`, `exponential` |
| Evaluator | `deepfense.training.evaluations.evaluator.Evaluator`. Metrics in `...evaluations.compute_eer.compute_eer`, `compute_mindcf.compute_mindcf`, `compute_actdcf.compute_actDCF`, `compute_cllr.calculate_CLLR`, `compute_eer_ci.compute_eer_ci`, `metrics.compute_f1` / `compute_accuracy` | |
| Checkpointing | `StandardTrainer.save_checkpoint(epoch, step, is_best)` writes the checkpoint and `best_model.pth`. `load_checkpoint(path, load_optimizer=True)`. `BaseTrainer.save_checkpoint` writes `last.pth` / `best.pth`. The state dict key is `model_state_dict`. | |
| Config | OmegaConf YAML (`deepfense/config/train.yaml`), with `model.frontend.type/args`, `model.backend`, `model.loss[]`, `data.train/val/test`, `training.*` | |
| Hub | `deepfense.hub.download_model`, `download_dataset`, `list_models` (HF only) | |

Registration caveat: `deepfense/__init__.py` is empty. Components register only when you `import deepfense.models` (and `deepfense.data`, `deepfense.training`), which `train.py` does via `from deepfense.models import *`.

**Frontends that need Hugging Face:**

- `eat`, `mert` and `aut_qwen` are HF-only. They raise an error for any other `source`. `eat` and `mert` also default to `trust_remote_code=True`, which executes remote code.
- `wav2vec2`, `hubert` and `wavlm` need HF only when `source: "huggingface"`. `from_pretrained` also accepts a local directory, but that is not documented.

**Local-file use (no network):** yes.

- `wavlm` with `source: "unil"` loads a Microsoft-format `.pt` through `torch.load(ckpt_path)` and the vendored `deepfense.models.modules.wavlm.wavlm.WavLM`/`WavLMConfig`. The checkpoint must have the keys `cfg` and `model`. This is exactly the format of `https://github.com/bshall/knn-vc/releases/download/v0.1/WavLM-Large.pt`, as used by knn-vc's `hubconf.py`.
- `wav2vec2` and `hubert` with `source: "fairseq"` load a local fairseq `.pt` through `deepfense.models.modules.fairseq_local.load_fairseq_model` (`torch.load(..., map_location="cpu", weights_only=False)`), without needing `fairseq` installed.

Caveats:

1. The `wavlm` "unil" path calls `torch.load` without `map_location` or `weights_only=False`. This is fine for a CPU-saved plain-dict checkpoint, but it is a risk under torch >= 2.6 defaults or with CUDA-saved tensors.
2. `load_state_dict(..., strict=False)` silently tolerates key mismatches.
3. `WavLMWrapper.forward` returns only the **final layer** (`extract_features(..., ret_layer_results=True)[0]` and then `x`). There is no layer selection or weighted-layer sum, so Kinvox would subclass it or register its own frontend.
4. `import deepfense.hub` imports `huggingface_hub` at module load. That is an installed dependency and needs no network.
5. Installing `deepfense` pulls in heavy dependencies (transformers, wandb, timm, seaborn).

---

## 2. ASVspoof5 baselines (`/home/user/oss/asvspoof5`)

- **URL:** https://github.com/asvspoof-challenge/asvspoof5
- **Commit:** `fe23d3053a0889b305d98c9e4cadf418c213d972`. Last commit 2024-09-15 12:42:58 -0400.
- **Code licence:** **no top-level LICENSE file.** Per-component:
  - `Baseline-AASIST/LICENSE`: "Copyright (c) 2021-present NAVER Corp." followed by MIT text. `Baseline-AASIST/NOTICE` lists the subcomponent asvspoof-challenge/2021 Baseline-RawNet2.
  - `evaluation-package/a_dcf.py`: in-file "MIT License, Copyright (c) 2024 shimhz".
  - `evaluation-package/util_table.py`: `__copyright__ = "Copyright 2020, Xin Wang"`, licence not stated.
  - `evaluation-package/calculate_modules.py`, `util.py`, `calculate_metrics*.py`, `evaluation*.py`: **not stated**.
  - `Tool-score-fusion/README.md`: "Copyright 2024 Wang Xin, Licensed under the Apache License, Version 2.0" (the code is from nii-yamagishilab/SpeechSPC-mini).
  - `Baseline-RawNet2/*`: not stated.
- **Model/weights licence:** not stated. **Data licence:** not stated. The ASVspoof5 database is referenced via asvspoof.org.
- **Architectures:** AASIST (raw waveform, sinc conv, graph attention; `Baseline-AASIST/models/AASIST.py`) and RawNet2 (`Baseline-RawNet2/model.py`, `SincConv`, `Residual_block`, `RawNet2`).
- **Training pipeline:**
  - AASIST: `python ./main.py --config ./config/AASIST_ASVspoof5.conf`. The config is a JSON `.conf` with `batch_size: 24`, `num_epochs: 100`, `loss: "CCE"`, `nb_samp: 64600`, Adam lr 1e-4 with cosine schedule. The loss is weighted CE with `[0.1, 0.9]`. No augmentation.
  - RawNet2: `python Main_RawNet2_baseline.py` with argparse, `batch_size 128`, 100 epochs, weighted CE `[0.1, 0.9]`.
- **Dependencies:**
  - AASIST README: Python 3.9, `pytorch==1.13.1 pytorch-cuda=11.7`. Requirements: `torchcontrib`, `numpy`, `soundfile`, `tensorboard`, `tqdm` (unpinned).
  - RawNet2 README: Python 3.7, `pytorch=1.8.0`, `librosa`, `tensorboardX==2.5`.
  - Evaluation package: scipy, numpy and pandas, with "No specific requirement on the version".
  - Fusion tool: scikit-learn, pandas, numpy.
- **Weights:** `Baseline-AASIST/models/weights/AASIST/best.pth` (1,275,639 bytes) is committed to the repo, so it is reachable via GitHub. The README reports `EER: 15.2%` on validation. There are no RawNet2 weights.
- **Training from scratch:** needs the ASVspoof5 release. `main.py` expects `ASVspoof5.train.metainfor.txt` and `ASVspoof5.dev.metainfor.txt` under `database_path`, which is hard-coded to the author's path and must be edited.
- **Hardware:** AASIST `main.py` raises `ValueError("GPU not detected!")` when the device is CPU, so it is GPU-only as written. RawNet2 falls back to CPU.
- **Model size:** not stated (the AASIST checkpoint is 1.3 MB).
- **Maintenance:** stale since 2024-09.
- **Relevance:** high. This is the reference for current metrics and baselines.
- **Reusable modules:**
  - `evaluation-package/calculate_modules.py`: `compute_eer`, `compute_mindcf`, `compute_actDCF`, `calculate_CLLR`, `compute_tDCF`, `compute_tDCF_legacy`, `compute_teer`, `compute_teer_accelerated`, `compute_Pmiss_Pfa_Pspoof_curves`, `obtain_asv_error_rates`.
  - `evaluation-package/a_dcf.py`: `CostModel`, `calculate_a_dcf`, `compute_a_det_curve`.
  - `evaluation-package/calculate_metrics.py`: `calculate_minDCF_EER_CLLR_actDCF`, `calculate_aDCF_tdcf_tEER`.
  - `Tool-score-fusion/score-fusion.py`: `fuse_llr_linear`, `fuse_llr_nonlinear`, `fit_gaussians`, `get_llrs`, `logistic_reg`, `get_calibration_affine`, `compute_sasv_eer`, `grid_search_rho`.
  - `Baseline-AASIST/models/AASIST.py` (MIT, NAVER).

### Special question 2

- **Models:** Track 1 CMs are **Baseline-RawNet2** and **Baseline-AASIST**. For Track 2 SASV, the README points to the external SASVC2022 fusion baseline and to `SASV2_Baseline` (branch `asvspoof5`, tag `ASVspoof.v0.0.1`). The local SASV2 clone is `main`, not `asvspoof5`.
- **Metrics:**
  - Track 1: **minDCF** (primary; `Pspoof=0.05, Cmiss=1, Cfa=10`), plus **CLLR, EER and actDCF**.
  - Track 2: **a-DCF** (primary), plus **min t-DCF and t-EER**. All of these are implemented.
- **Licence of the metric code:**
  - `a_dcf.py` is MIT.
  - The fusion tool is Apache-2.0.
  - `calculate_modules.py` (EER/minDCF/actDCF/CLLR/t-DCF/t-EER) has **no licence**, and its t-DCF functions come from the asvspoof.org code, which NII labels CC BY-NC-SA 4.0.
  - The repo has no top-level LICENSE.
  - Treat the non-MIT, non-Apache files as "all rights reserved / unclear". Reimplement them.

---

## 3. SASV2_Baseline (`/home/user/oss/SASV2_Baseline`)

- **URL:** https://github.com/sasv-challenge/SASV2_Baseline
- **Commit:** `032f2e82b2de84a97cedcfc06122cb862a98f3ff` (branch `main`). Last commit 2024-05-31 13:19:32 -0400.
- **Code licence:** `LICENSE`: "MIT License / Copyright (c) 2023 sasv-challenge". The vendored WeNet files (`models/wenet/**`) carry "Copyright 2019 Mobvoi Inc." / Apache-2.0 headers. The README says it is based on clovaai/voxceleb_trainer and msh9184/ska-tdnn (their licences are not stated here).
- **Weights licence:** not stated. **Data licence:** not stated (uses VoxCeleb2, ASVspoof2019 LA, MUSAN, RIRS_NOISES).
- **Architectures:** ECAPA-TDNN (16.7M params), MFA-Conformer (20.9M), SKA-TDNN (29.4M), as stated in the README table. All take 80-dim log-mel input (`--num_mels 80`, `--log_input True`). The embedding size is 192 (`--num_out`).
- **Training pipeline:**
  - Stage 1: VoxCeleb2 speaker pre-training (`stage1/VoxCeleb2/trainSpeakerNet.py`).
  - Stage 2: copy-synthesis training. `stage2/README.md` says "will be released soon", so there is **no code**.
  - Stage 3: in-domain fine-tuning (`stage3/ASVspoof2019/trainSASVNet.py`), configured with argparse.
  - Loss `sasv_e2e_v1` = `aamsoftmax` over speakers plus one spoof class (`num_class = 40 or 20 speakers + 1 spoof`), plus `angleproto_sasv`.
  - Augmentation: MUSAN noise and RIR (`--musan_path`, `--rir_path`), and SpecAugment (`models/specaugment.py`).
  - Optimizer: AdamW with cosine annealing and warm restarts.
- **Dependencies:** `torch==1.12.1+cu113`, `torchaudio==0.12.1+cu113` (from download.pytorch.org, blocked), plus numpy, scipy, scikit-learn, tqdm, pyyaml, soundfile. Python 3.9 and `cudatoolkit=11.3`.
- **Weights:** Google Drive only. Examples: ECAPA-TDNN `https://drive.google.com/file/d/1wazmfXOP5jv4Ynn3SNYhNKJs2e_z86ue`, MFA-Conformer `.../1R8koiGMFzCRl0v8gPBYYSD21ZKOks9nm`, SKA-TDNN `.../1buMtltChZxdQyBqQkUQwohgqV_vubGfU`, plus about 40 more Drive links in the README summary table. **All are blocked.**
- **Training from scratch:** Stage 3 alone is feasible from ASVspoof2019 LA. The protocols (`stage3/ASVspoof2019/protocols/*.txt`) and speaker metadata (`spk_meta/*.pk`, pickles) are included. The best results need Stage 1 on VoxCeleb2, and Stage 2 has no code.
- **Hardware:** CUDA-only. `SASVNet.forward` calls `.cuda()` unconditionally, it imports `torch.cuda.amp`, and it loads with `map_location="cuda:%d"`. Batch size 160 (`num_spk 40 × num_utt 2` plus spoof), `max_frames 500`.
- **Maintenance:** stale (2024-05).
- **Relevance:** medium. Useful if Kinvox needs speaker verification with spoof awareness.
- **Reusable modules:**
  - `stage3/ASVspoof2019/models/{ECAPA_TDNN,MFA_Conformer,SKA_TDNN}.py` (`MainModel`).
  - `loss/sasv_e2e_v1.py` (`LossFunction`), `loss/aamsoftmax.py`, `loss/angleproto_sasv.py`.
  - `metrics.py` `get_all_EERs` (SASV-EER, SV-EER, SPF-EER, using sklearn `roc_curve` and scipy `brentq`).
  - `DatasetLoader.py` (MUSAN/RIR augmentation).
- **Legal:** MIT plus Apache-2.0 (WeNet). Compatible.
- **Incorporate vs external:** model files can be vendored with notices. Keep it as a reference otherwise, because it is CUDA-hardcoded and uses an old torch.

### Special question 3

- **Speaker/CM models:** ECAPA-TDNN, MFA-Conformer and SKA-TDNN. There is **no separate CM**. It is a **single integrated SASV embedding**: one network is trained so that the embedding rejects both non-target and spoofed trials, with the spoof treated as an extra class in AAM-softmax plus a SASV angular-prototypical term.
- **Fusion:** this is **neither score-level nor embedding-level fusion**. Scoring is the cosine similarity between the mean enrolment embedding and the test embedding (`SASVNet.evaluateFromList`: `F.cosine_similarity(enr, tst)` after L2 normalisation). Score-level ASV+CM fusion lives in the separate SASVC2022 baseline and in the asvspoof5 `Tool-score-fusion`.
- **Weights needed:** optional Stage 1/2/3 checkpoints via `--initial_model`, all on Google Drive (blocked). Training from random initialisation is possible.

---

## 4. SSL_Anti-spoofing (`/home/user/oss/SSL_Anti-spoofing`)

- **URL:** https://github.com/TakHemlata/SSL_Anti-spoofing
- **Commit:** `4acaa61dcef5f7610f43aa4d0b29c4559b970cd2`. Last commit 2023-09-26 10:05:06 +0530.
- **Code licence:** `LICENSE`: "MIT License / Copyright (c) 2022 Hemlata". The bundled `fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1/LICENSE` is "MIT License, Copyright (c) Facebook, Inc. and its affiliates" (fairseq version `1.0.0a0`). `core_scripts/` is a copy of NII scripts (Xin Wang copyright headers; BSD-3 in the NII repo). The t-DCF code in `eval_metric_LA.py` has no header and follows the asvspoof.org lineage (see the cross-cutting note).
- **Weights licence:** not stated. **Data:** ASVspoof 2019 LA (Edinburgh DataShare) and 2021 LA/DF (Zenodo); licences not stated.
- **Architecture:** fine-tuned wav2vec 2.0 XLS-R 300M (`model.py` `SSLModel`, via `fairseq.checkpoint_utils.load_model_ensemble_and_task`) feeding an AASIST back end (`GraphAttentionLayer`, `HtrgGraphAttentionLayer`, `GraphPool`, `Residual_block`, `Model`). `Simplified_CM_solution.py` is a lighter variant.
- **Training pipeline:**
  - Entry: `main_SSL_LA.py` / `main_SSL_DF.py` (argparse).
  - Loss: weighted CE `[0.1, 0.9]`, lr 1e-6, batch 14.
  - RawBoost augmentation (`RawBoost.py`, `--algo 0..8`, default 5 = LnL convolutive + ISD additive).
  - Protocols included in `database/ASVspoof_LA_cm_protocols` (2019 train/dev/eval and 2021 LA eval) and `database/ASVspoof_DF_cm_protocols` (2021 DF eval).
- **Dependencies:** README: Python 3.7, `torch==1.8.1+cu111`, `torchvision==0.9.1+cu111`, `torchaudio==0.8.1` (download.pytorch.org, blocked), `pip install --editable` of the bundled fairseq. Requirements: `librosa==0.9.1`, `tensorboardX==2.5`.
- **Weights:**
  - XLS-R: README links `https://github.com/pytorch/fairseq/tree/main/examples/wav2vec/xlsr`, and the file is hosted on dl.fbaipublicfiles.com (blocked). `model.py` hard-codes `cp_path = 'xlsr2_300m.pt'`.
  - CM checkpoints: `https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB` (blocked).
- **Training from scratch:** feasible with ASVspoof2019 LA audio and a local XLS-R `.pt`.
- **Hardware:** `device = 'cuda' if available else 'cpu'`. The README assumes a GPU (`CUDA_VISIBLE_DEVICES=0`). Fine-tuning a 300M model on CPU is impractical.
- **Model size:** not stated. The script prints `nb_params` at runtime.
- **Maintenance:** stale (2023-09).
- **Relevance:** high as a reference recipe (XLS-R + AASIST + RawBoost is a strong baseline). DeepFense already reimplements this combination.
- **Reusable modules:** `model.py` AASIST graph modules, `RawBoost.py` (`LnL_convolutive_noise`, `ISD_additive_noise`, `SSI_additive_noise`), `data_utils_SSL.py`.
- **Legal:** MIT. The metric file has unclear provenance.
- **Incorporate vs external:** model and RawBoost code can be vendored under MIT. Avoid the `fairseq` dependency (use DeepFense's `fairseq_local` loader or a vendored equivalent). Do not copy `eval_metric_LA.py`.

---

## 5. rawnet2-antispoofing (`/home/user/oss/rawnet2-antispoofing`)

- **URL:** https://github.com/eurecom-asp/rawnet2-antispoofing
- **Commit:** `e259c539afd0252028b2d7d273db567f7f2d9a0f`. Last commit 2023-08-08 10:08:02 +0530.
- **Code licence:** `LICENSE`: "MIT License / Copyright (c) 2021 eurecom-asp". `tDCF_python/eval_metrics.py` has no header (asvspoof.org lineage).
- **Weights/data licence:** not stated. No weights are provided.
- **Architecture:** RawNet2 (`model.py`: `SincConv`, `Residual_block`, `RawNet` with GRU, `nb_samp 64000`, `first_conv 128`, `gru_node 1024`). `LFCC_high_resolution_baseline/*.m` (MATLAB LFCC-GMM) and `SVM_fusion/SVM_fusion.m` (MATLAB).
- **Training pipeline:** `main.py --track=logical --loss=CCE --lr=0.0001 --batch_size=32`. Config in `model_config_RawNet2.yaml`. Weighted CE `[1.0, 9.0]`. No augmentation.
- **Dependencies:** README: Python 3.6.10, `pytorch=1.4.0`. Requirements: `numba==0.48`, `numpy==1.17.0`, `librosa==0.7.2`, `pyyaml==5.4`, `tensorboardX==2.1`, `matplotlib==3.0.2`, SoundFile. These are very old.
- **Weights:** none.
- **Training from scratch:** ASVspoof2019 LA plus protocols from `--protocols_path` (default `database/ASVspoof2019_LA_cm_protocols/`, **not included in the repo**).
- **Hardware:** CUDA if available, else CPU. Batch 32.
- **Model size:** not stated.
- **Maintenance:** stale (2023-08). The README points to "Updated code" in asvspoof-challenge/2021.
- **Relevance:** low to medium. The SincConv layer is reusable.
- **Reusable modules:** `model.py` `SincConv` (mel-initialised sinc band-pass filters) and `Residual_block`.
- **Legal:** MIT (metric file excepted).
- **Incorporate vs external:** SincConv can be vendored under MIT. Prefer the asvspoof5 / AASIST copy.

---

## 6. NII project-NN-Pytorch-scripts (`/home/user/oss/nii`, sparse)

- **URL:** https://github.com/nii-yamagishilab/project-NN-Pytorch-scripts
- **Commit:** `b529705b65588d62db17b56f98636ee734ff725e`. Last commit 2026-09-05 02:51:02 +0900. Sparse checkout of `core_scripts`, `project/03-asvspoof-mega`, `project/07-asvspoof-ssl`, `sandbox`.
- **Code licence:** `LICENSE`: "BSD 3-Clause License / Copyright (c) 2022, Xin Wang, National Institute of Informatics". **Exception:** `sandbox/eval_asvspoof.py` says "Python Function from min tDCF on asvspoof.org. All functions before tDCF_wrapper are licensed by Creative Commons ... Attribution-NonCommercial-ShareAlike 4.0 International". That covers `protocol_parse_*`, `obtain_asv_error_rates`, `compute_det_curve`, `compute_det_curve_sets`, `compute_eer`, `compute_tDCF_legacy` and `compute_tDCF`.
- **Weights licence:** not stated. **Data:** ASVspoof 2019 LA (`https://doi.org/10.7488/ds/2555`); licence not stated.
- **Architectures:**
  - `03-asvspoof-mega`: 36 variants named `{lfcc,lfb,spec2}-lcnn-{fixed,lstmsum,attention}-{am,oc,p2s,sig}`, plus `rawnet2`. The LCNN is built inline in each `model.py` (`Conv2d` + `nii_nn.MaxFeatureMap2D` stacks).
  - `07-asvspoof-ssl`: SSL front ends (`W2V-XLSR`, `W2V-Large1/2`, `W2V-Small`, `HuBERT-XL`; frozen `fix` or fine-tuned `ft`) with LCNN-LSTM-GAP (`LLGF`), LCNN-GAP (`LGF`) or GAP (`GF`) back ends, plus an `LFCC-LLGF` baseline.
- **Training pipeline:**
  - Entry: `03-asvspoof-mega/01_main.py` + `01_config.py`, driven by `00_demo.sh <model>/<run>`. `07-asvspoof-ssl/main.py` + `config_*.py`, driven by `00_demo.sh`.
  - Config: Python modules plus `core_scripts.config_parse`.
  - Losses: AM-softmax, OC-softmax, P2SGrad, sigmoid.
  - No augmentation in these projects.
- **Dependencies:** `env.yml`: `python=3.8`, `pytorch=1.7.0`, `cudatoolkit=11.0`, `torchvision=0.8.0`, `scipy=1.4.1`, `numpy=1.18.1`, pandas. The 07 models `import fairseq`.
- **Missing from the sparse checkout:** `core_modules/` (`a_softmax`, `am_softmax`, `oc_softmax`, `p2sgrad`), which the 03 models import. The 03/07 projects are not runnable as checked out.
- **Weights:**
  - `03-asvspoof-mega/00_demo.sh`: `https://zenodo.org/record/6456692/files/${MODELNAME}` and `.../project-03-asvspoof-mega-conv.tar`.
  - `07-asvspoof-ssl/00_demo.sh`: `https://zenodo.org/record/6456692/files/project-07-asvspoof-ssl.tar` and the toy set `https://zenodo.org/record/6456704/files/project-04-toy_example.tar.gz`.
  - `01_download_ssl.sh`: `https://dl.fbaipublicfiles.com/fairseq/wav2vec/{xlsr_53_56k.pt,wav2vec_small.pt,w2v_large_lv_fsh_swbd_cv.pt,libri960_big.pt}` and `https://dl.fbaipublicfiles.com/hubert/hubert_xtralarge_ll60k.pt`.
  - **All blocked.**
- **Training from scratch:** ASVspoof2019 LA converted to WAV under `DATA/asvspoof2019_LA/{train_dev,eval}`. The protocol is parsed by `protocol_parse`.
- **Hardware:** `01_main.py` uses CUDA if available, else CPU (`--no-cuda` flag). The README says a full demo takes more than 10 h.
- **Model size:** not stated.
- **Maintenance:** active (2026-09-05).
- **Relevance:** high for lightweight CPU-friendly CMs (LFCC-LCNN) and for statistics and evaluation methodology.
- **Reusable modules:**
  - `sandbox/util_frontend.py`: `LFCC` ("based on asvspoof.org baseline matlab code"), `LFB`, `Spectrogram`, `MFCC`, `linear_fb`, `delta`, `stft_wrapper`.
  - `sandbox/block_nn.py`: `MaxFeatureMap2D`, `SelfWeightedPooling`, `BLSTMLayer`, `SincFilter`.
  - `sandbox/block_rawnet.py`: `SincConv2`, `FMS`, `Residual_block`, `RawNet`.
  - `sandbox/eval_biometric_teer.py`: `compute_t_eer`.
  - `sandbox/eval_biometric_cllr.py`: `compute_cllr`, `compute_min_cllr`, `optimal_llr`, `pavx`.
  - `project/03-asvspoof-mega/03_fuse_score_evaluate.py`: simple score averaging.
  - `07-asvspoof-ssl/model-*/model.py`: `SSLModel` (a fairseq wrapper; a module-level global loads `SSL_pretrained/xlsr_53_56k.pt`).
- **Legal:** BSD-3 is compatible with Apache/MIT if the notice is kept. **CC BY-NC-SA 4.0 is not compatible with commercial use**, so the t-DCF/EER functions in `eval_asvspoof.py` must not be used.
- **Incorporate vs external:** vendor `LFCC`/`LFB`/`Spectrogram` and `MaxFeatureMap2D` with the BSD-3 notice. Check that the vendored functions' dependencies (`sandbox.util_dsp`, `core_scripts.data_io.conf`) are also BSD-3; they are in the same repo.

### Special question 6

- **LFCC/LCNN code:** `sandbox/util_frontend.py` (`LFCC`, `LFB`, `Spectrogram`, `MFCC`) together with `sandbox/block_nn.py` (`MaxFeatureMap2D`). The LCNN body is written inline in each `project/03-asvspoof-mega/*/0N/model.py`.
- **SSL front-end code:** `project/07-asvspoof-ssl/model-*/model.py` `SSLModel`, which needs `fairseq` and a local `.pt`.
- **Licence:** yes, **BSD-3-Clause** for the repo, except the CC BY-NC-SA 4.0 functions in `sandbox/eval_asvspoof.py`.

---

## 7. knn-vc (`/home/user/oss/knn-vc`)

- **URL:** https://github.com/bshall/knn-vc
- **Commit:** `c616845c4e309e24d5927f15adbdf277a3d65358`. Last commit 2026-01-16 13:16:04 -0500.
- **Code licence:** `LICENSE`: "MIT License / Copyright (c) 2023 MediaLab, Department of Electrical & Electronic Engineering, Stellenbosch University". `wavlm/WavLM.py` and `wavlm/modules.py` headers: "Copyright (c) 2021 Microsoft, Licensed under The MIT License". `hifigan/` is adapted from jik876/hifi-gan (licence not stated in this repo).
- **Weights licence:** not stated. The README says: "The frozen WavLM encoder taken from the original WavLM authors, which we host here for convenience and torch hub integration". It gives no licence for the WavLM weights or the HiFiGAN checkpoints. **Data:** LibriSpeech train-clean-100 (splits in `data_splits/`); licence not stated.
- **Architecture:** WavLM-Large encoder (layer 6, `SPEAKER_INFORMATION_LAYER = 6` in `matcher.py`), k-nearest-neighbour regression (`KNeighborsVC`), and a HiFi-GAN vocoder on WavLM features (`hifigan/models.py` `Generator`, `config_v1_wavlm.json`).
- **Training pipeline:** only the vocoder is trained. `prematch_dataset.py` computes features, then `python -m hifigan.train ... --config hifigan/config_v1_wavlm.json`. It needs librosa, tensorboard, matplotlib, fastprogress and scipy.
- **Dependencies:** `hubconf.py`: `dependencies = ['torch', 'torchaudio', 'numpy']`. README: Python >= 3.10, torch >= 2.0.
- **Weights (GitHub releases, reachable):**
  - `https://github.com/bshall/knn-vc/releases/download/v0.1/WavLM-Large.pt`
  - `https://github.com/bshall/knn-vc/releases/download/v0.1/prematch_g_02500000.pt`
  - `https://github.com/bshall/knn-vc/releases/download/v0.1/g_02500000.pt`
- **Hardware:** default `device='cuda'`. `wavlm_large()` falls back to CPU with a warning, but `hifigan_wavlm()` does not, so pass `device='cpu'` explicitly.
- **Model size:** not stated in the README. The loaders print the parameter count at runtime.
- **Maintenance:** 2026-01-16.
- **Relevance:** high. It is both an attack generator (any-to-any VC) and the only reachable host of a WavLM-Large checkpoint.
- **Reusable modules:** `wavlm/WavLM.py` (`WavLM`, `WavLMConfig`, `extract_features(source, output_layer=..., ret_layer_results=...)`), `wavlm/modules.py`, `matcher.py` (`KNeighborsVC.get_features`, `get_matching_set`, `match`), `hifigan/models.py` (`Generator`), `hifigan/utils.py` (`AttrDict`).
- **Legal:** MIT for the code. The WavLM weight licence is not stated here; check Microsoft's unilm terms separately.
- **Incorporate vs external:** vendor `wavlm/*.py` (MIT, keep the Microsoft header). Fetch the weights from the GitHub release.

### Special question 4 (knn-vc part)

- **Exact release URLs:** as listed above.
- **Checksum:** none. `torch.hub.load_state_dict_from_url(url, map_location=device, progress=progress)` is called **without `check_hash`**, and the knn-vc filenames carry no hash suffix.
- **WavLM weight licence per repo:** not stated. The repo only says the file was "taken from the original WavLM authors" and points to https://github.com/microsoft/unilm/tree/master/wavlm.
- **Loading WavLM layer features without torch.hub network access:**
  1. Copy `knn-vc/wavlm/WavLM.py` and `knn-vc/wavlm/modules.py` (keep them as the package `wavlm`, since `WavLM.py` does `from .modules import ...`). They only need `torch` and `numpy`.
  2. `ckpt = torch.load("WavLM-Large.pt", map_location="cpu")`, then `cfg = WavLMConfig(ckpt["cfg"])`, `m = WavLM(cfg)`, `m.load_state_dict(ckpt["model"])`, `m.eval()`.
  3. For layer 6: `feats = m.extract_features(wav16k, output_layer=6, ret_layer_results=False)[0]`. For all layers: `rep, layer_results = m.extract_features(wav, output_layer=m.cfg.encoder_layers, ret_layer_results=True)[0]`, then `[x.transpose(0,1) for x, _ in layer_results]`. This is the same code as `matcher.py` lines 117-122. `layer_results` includes the pre-transformer input as element 0.

  Alternatively, place the file at `$TORCH_HOME/hub/checkpoints/WavLM-Large.pt` so that `load_state_dict_from_url` finds it in the cache. Load the hub repo locally with `torch.hub.load('/home/user/oss/knn-vc', 'wavlm_large', source='local', device='cpu')`.

  The same `.pt` works with DeepFense's `wavlm` frontend (`source: "unil"`).

---

## 8. hubert (bshall) (`/home/user/oss/hubert`)

- **URL:** https://github.com/bshall/hubert
- **Commit:** `c01819f21aa07393b213189094e85adbf5fbb8d7`. Last commit 2024-10-01 12:01:41 +0200.
- **Code licence:** `LICENSE`: "MIT License / Copyright (c) 2021 Benjamin van Niekerk".
- **Weights licence:** not stated. **Data:** LibriSpeech (openslr.org/12), licence not stated.
- **Architecture:** HuBERT-Base-style encoder reimplemented in `hubert/model.py` (`Hubert`, `HubertSoft`, `HubertDiscrete`, `FeatureExtractor`, `TransformerEncoder`), with k-means (100 clusters, sklearn) for discrete units.
- **Training:** `train.py` (DDP; `--warmstart` loads the hubert-discrete release with `map_location={"cuda:0": f"cuda:{rank}"}`), `cluster.py`, `encode.py`.
- **Dependencies:** `hubconf.py`: `torch`, `torchaudio`, `sklearn`. No pins.
- **Weights (GitHub releases v0.2, reachable):**
  - `https://github.com/bshall/hubert/releases/download/v0.2/hubert-discrete-96b248c5.pt`
  - `https://github.com/bshall/hubert/releases/download/v0.2/hubert-soft-35d9f29f.pt`
  - `https://github.com/bshall/hubert/releases/download/v0.2/kmeans100-50f36a95.pt`
- **Checksum:** the filenames carry torch.hub-style hash prefixes (`96b248c5`, `35d9f29f`, `50f36a95`), but `load_state_dict_from_url` is called **without `check_hash=True`**, so nothing is verified.
- **Hardware:** the README and `encode.py` use `.cuda()`. The hubconf loaders call `load_state_dict_from_url` without `map_location`. The warm-start code maps `cuda:0`, which implies the checkpoints hold CUDA tensors. On a CPU-only host, load them manually with `map_location="cpu"`.
- **Model size:** not stated.
- **Maintenance:** 2024-10.
- **Relevance:** attack generation (Soft-VC pipeline). The HuBERT encoder is not HF/fairseq-compatible.
- **Reusable modules:** `hubert/model.py` (`HubertSoft.units`, `HubertDiscrete.units`).
- **Legal:** MIT code. Weight licence not stated.
- **Incorporate vs external:** use it as an external generator tool. There is no need to vendor it into the CM.

---

## 9. acoustic-model (bshall) (`/home/user/oss/acoustic-model`)

- **URL:** https://github.com/bshall/acoustic-model
- **Commit:** `803686138ac5bf8ae3925b63cdb8a195de11681a`. Last commit 2026-03-10 10:29:38 -0400.
- **Code licence:** `LICENSE`: "MIT License / Copyright (c) 2021 Benjamin van Niekerk".
- **Weights/data licence:** not stated (trained on LJSpeech; dataset licence not stated in the repo).
- **Architecture:** `acoustic/model.py` `AcousticModel` (`Encoder`, `Decoder`), mapping soft/discrete units to a mel spectrogram.
- **Training:** `train.py`, `mels.py`, `generate.py`. Splits are in the GitHub release v0.1.
- **Dependencies:** hubconf: `torch`, `torchaudio`.
- **Weights (GitHub releases v0.1, reachable):**
  - `https://github.com/bshall/acoustic-model/releases/download/v0.1/hubert-discrete-d49e1c77.pt`
  - `https://github.com/bshall/acoustic-model/releases/download/v0.1/hubert-soft-0321fd7e.pt`
- **Hardware:** not stated.
- **Model size:** not stated.
- **Relevance:** attack generation only. It is single-speaker (LJSpeech target).
- **Legal / incorporate:** MIT. Use as an external tool.

## 10. hifigan (bshall) (`/home/user/oss/hifigan`)

- **URL:** https://github.com/bshall/hifigan
- **Commit:** `49c16c935cea45ba4073811de974d9ae277c3bc9`. Last commit 2023-07-19 14:58:15 +0200.
- **Code licence:** `LICENSE`: "MIT License / Copyright (c) 2021 Benjamin van Niekerk".
- **Weights/data licence:** not stated (LJSpeech).
- **Architecture:** HiFi-GAN generator and discriminators (`hifigan/generator.py`, `hifigan/discriminator.py`).
- **Training:** `train.py`, `resample.py`.
- **Dependencies:** `requirements.txt`: `torch==1.9.1`, `torchaudio==0.9.1`, `tensorboard==2.7.0`, `tqdm==4.62.3`.
- **Weights (GitHub releases v0.1, reachable):**
  - `https://github.com/bshall/hifigan/releases/download/v0.1/hifigan-67926ec6.pt`
  - `.../hifigan-hubert-discrete-bbad3043.pt`
  - `.../hifigan-hubert-soft-65f03469.pt`
- **Checksum:** none; `load_state_dict_from_url` has no `check_hash`. `map_location` is exposed as a parameter.
- **Relevance:** vocoder for Soft-VC attack generation.
- **Legal / incorporate:** MIT. Use as an external tool.

### Special question 4 (vocoders)

- Soft-VC vocoders are hosted at `bshall/hifigan` releases v0.1 (URLs above).
- The knn-vc WavLM vocoders are `prematch_g_02500000.pt` and `g_02500000.pt` at `bshall/knn-vc` releases v0.1.
- None of these loaders use `check_hash`. The only "hashes" are the 8-hex filename suffixes on the hubert, acoustic-model and hifigan files, and they are not verified. Kinvox should record its own SHA-256 after download.

---

## 11. ZipVoice (`/home/user/oss/ZipVoice`)

- **URL:** https://github.com/k2-fsa/ZipVoice
- **Commit:** `2f7326fbfe999a3ad179e3f1af82a424d4a62819`. Last commit 2025-12-02 16:58:26 +0800.
- **Code licence:** `LICENSE`: "Apache License / Version 2.0, January 2004".
- **Model/weights licence:** **not stated in the repo**. The weights live at HF `k2-fsa/ZipVoice` (subfolders `zipvoice/`, `zipvoice_distill/`), and their model card cannot be inspected here.
- **Data licence:** not stated. Training recipes cover Emilia (`egs/zipvoice/run_emilia.sh`), LibriTTS (`run_libritts.sh`) and custom data. The README says the OpenDialog dataset is on HF / ModelScope.
- **Architecture:** flow-matching zero-shot TTS (Zipformer text encoder plus flow-matching decoder), with a Vocos vocoder (`charactr/vocos-mel-24khz`). Variants: ZipVoice, ZipVoice-Distill, ZipVoice-Dialog, ZipVoice-Dialog-Stereo. The README says "only 123M parameters".
- **Training:** `zipvoice/bin/train_zipvoice.py`, `train_zipvoice_distill.py`, `train_zipvoice_dialog*.py`, driven by `egs/zipvoice/run_*.sh`. Uses lhotse and **k2** ("k2 is necessary for training").
- **Dependencies:** `requirements.txt` (unpinned): torch, torchaudio, numpy, lhotse, huggingface_hub, safetensors, tensorboard, vocos, pydub, cn2an, inflect, jieba, piper_phonemize (from `k2-fsa.github.io/icefall/piper_phonemize.html`), pypinyin, `setuptools<81`. k2 example: `k2==1.24.4.dev20250208+cuda12.1.torch2.5.1`.
- **Weights:**
  - `hf_hub_download("k2-fsa/ZipVoice", "{zipvoice|zipvoice_distill}/model.pt|model.json|tokens.txt")`.
  - ONNX: `text_encoder.onnx`, `fm_decoder.onnx`, `*_int8.onnx`.
  - `Vocos.from_pretrained("charactr/vocos-mel-24khz")`.
  - **All on HF (blocked).**
  - Offline flags exist: `--model-dir` (needs `model.pt`/`model.json`/`tokens.txt`) and `vocos_local_path` (`config.yaml` + `pytorch_model.bin`).
- **Hardware:** inference picks CUDA, then MPS, then CPU automatically.
- **Maintenance:** 2025-12.
- **Relevance:** high as a modern zero-shot TTS **attack generator** for spoof data.
- **Reusable modules:** `zipvoice/bin/infer_zipvoice.py`, `infer_zipvoice_onnx.py`, `onnx_export.py`, `zipvoice/tokenizer/tokenizer.py` (`EmiliaTokenizer`, `LibriTTSTokenizer`, `EspeakTokenizer`, `SimpleTokenizer`).
- **Legal:** Apache-2.0 code. Weight and training-data licences are not stated in the repo; verify them before generating or distributing spoof corpora.
- **Incorporate vs external:** use as an external tool.

### Special question 5

- **Model licence:** not stated in the repo (the code is Apache-2.0).
- **Zero-shot cloning:** yes. Inference takes `--prompt-wav prompt.wav --prompt-text "<transcription>"`. The README says "High-quality voice cloning" and recommends prompts under 3 s.
- **CPU feasibility:** yes, per the README:
  - "When running on CPU, you can pass the `--num-thread` parameter" (1 thread by default).
  - "CPU speedup with ONNX: ... `zipvoice.bin.infer_zipvoice_onnx` ... `--onnx-int8 True`" (dialog models not yet supported). "Don't use ONNX on GPU".
  - The distilled model reduces the number of flow steps.
- **sherpa-onnx:** the README's "CPU Deployment" section says "Check [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/pull/2487#issuecomment-3227884498) for the C++ deployment solution on CPU". That is the only sherpa reference in the repo. The ONNX export itself is `zipvoice/bin/onnx_export.py`.

---

## Out of scope

`/home/user/oss/MS-SNSD` (microsoft/MS-SNSD, commit `fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742`, 2023-01-20) is also present. It contains only data folders (`clean_test`, `clean_train`, `noise_train`), and no LICENSE file was found in the checkout. It was not audited.

## Recommendations for Kinvox

1. **Depend on `deepfense==0.2.2` via PyPI** for the frontend/backend/loss/trainer framework. Use `wavlm` (`source: unil`) with the knn-vc GitHub-release `WavLM-Large.pt`, and `wav2vec2`/`hubert` (`source: fairseq`) only if local `.pt` files can be sourced another way. Add a small Kinvox frontend that returns selected or weighted WavLM layers.
2. **Vendor, with notices:**
   - NII `LFCC`/`LFB`/`MaxFeatureMap2D` (BSD-3)
   - the knn-vc `wavlm/` module (MIT, Microsoft header)
   - the AASIST model (MIT, NAVER)
   - asvspoof5 `a_dcf.py` (MIT)
   - the asvspoof5 score-fusion tool (Apache-2.0)
3. **Write Kinvox's own EER, minDCF, t-DCF and t-EER** code. Do not copy the ASVspoof t-DCF lineage, which is CC BY-NC-SA 4.0 in NII or has no licence in the other copies.
4. **Attack generation:** knn-vc and Soft-VC (bshall, GitHub releases, reachable) are usable now. ZipVoice needs its HF weights, and their licence must be confirmed.
5. **Blocked weights:** SASV2 (Drive), SSL_Anti-spoofing CM (Drive), NII (Zenodo), XLS-R / HuBERT-XL (fbaipublicfiles) and DeepFense zoo / ZipVoice (HF) all need an alternative transfer path, or must be trained from scratch.
