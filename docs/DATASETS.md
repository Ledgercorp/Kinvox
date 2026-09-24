# Evaluation data: sources, licences, what could and could not be obtained

Nothing under `backend/eval_data/` is committed. `SOURCES.json` and `MANIFEST.json` in that
folder record where every file came from; this page is the human-readable version.

## Obtained and used

| Set | Role | Source | Licence | Notes |
|---|---|---|---|---|
| LibriSpeech test-other, 10 speakers × 10 utterances | A/B genuine; 10 clone targets | Copy inside the Resemblyzer repo (`audio_data/`) | CC BY 4.0 | Read audiobook speech, 16 kHz FLAC. Clean, not conversational. |
| LibriSpeech train-clean-100, 251 speakers × 1 utterance | B impostors; 28 promoted to clone targets (first 8 s = enrollment, remainder = one genuine trial) | same | CC BY 4.0 | |
| "dt" real/clone set: 12 real excerpts, 6 YouTube voice clones (~2019) | 1 clone target, C (manual generator) | Resemblyzer repo `audio_data/donald_trump` | unstated | Local evaluation only; pinned to the final fold. |
| **YourTTS clones** of every clone target: 6 scam lines + 3 challenge phrases each | C (seen generator), Cq | Generated locally with Coqui YourTTS (GitHub release `v0.10.1_models`, sha256 `7cd88d2d…`) from the target's enrollment clip | Model: CC BY-NC-ND 4.0 | Zero-shot TTS cloning, VITS-based, 2022. Used only to evaluate; never shipped, never committed. |
| **FreeVC clones** of final-fold targets (and train fold) | C (unseen generator), Cq | LJSpeech-VITS speaks the text; FreeVC24 (release `v0.13.0_models`, sha256 `fe0a735f…`) converts it to the target voice | MIT | Voice conversion, WavLM-based, 2022. Never present in the calibration fold. |
| VCTK-VITS, 24 speakers × 3 lines; LJSpeech-VITS, 6 lines | D synthetic, no target | Coqui releases `v0.6.1_models` (sha256 `ad753e52…`, `061ed890…`) | Apache-2.0 | |
| espeak-ng formant voices | D toy, and ASR smoke tests | `espeak-ng` (apt) | GPL-3.0 | Excluded from every validation decision. |

Channel conditions are simulated on top of every clip: telephone (8 kHz, 300–3400 Hz, μ-law),
Opus ~7 kbps, MP3 ~27 kbps, pink noise at 20 and 10 dB SNR.

## Researched, not obtainable from this environment

All of these are hosted on Zenodo, Edinburgh DataShare, Hugging Face or the ASVspoof site,
none of which the environment's network policy allows. Licences were checked from the
published terms so they can be fetched later where the network permits.

| Dataset | What it would give | Licence | Host |
|---|---|---|---|
| ASVspoof 2019 LA / PA | 2019-era TTS/VC spoofs of VCTK speakers (LA); replays through 27 device/room setups (PA) | ODC-By 1.0 | Edinburgh DataShare |
| ASVspoof 2021 LA / DF | Codec-transmitted spoofs (LA); 600k+ deepfakes incl. compressed (DF) | ODC-By 1.0 / CC BY 4.0 | Zenodo |
| ASVspoof 5 | Crowdsourced speakers, modern TTS/VC, adversarial attacks | CC BY 4.0 | Zenodo |
| In-the-Wild (Müller et al. 2022) | Real-world celebrity deepfakes from the web | CC BY-NC 4.0 (research) | deepfake-total.com |
| WaveFake | Vocoder-based fakes of LJSpeech/JSUT | CC BY-SA 4.0 | Zenodo |
| MLAAD | Multi-language, 50+ TTS systems | CC BY-NC 4.0 | Hugging Face |
| CodecFake | Neural-codec-based fakes | CC BY 4.0 | Hugging Face |
| VoxCeleb1 test | Real conversational speech, many speakers, real channels | CC BY 4.0 (metadata); audio from YouTube | Oxford VGG |
| ReMASC / ASVspoof 2017 | Replay recordings through phones and rooms | research licences | Zenodo / DataShare |

## Categories and what is missing

| Category | Status |
|---|---|
| A, B genuine | Present (read speech only). |
| C clone of enrolled speaker | Present: 2 open-source 2022 generators. Missing: 2024+ zero-shot systems and commercial services. |
| D synthetic other speaker | Present. |
| E replayed genuine | **Missing.** Requires physical re-recording or a replay dataset. |
| F replayed clone | **Missing.** |
| G compressed/noisy C–F | Present for C/D (simulated), missing for E/F. |
| Real phone calls, real families, children, elderly voices, within-family impostors | **Missing.** |

## Legal notes

- LibriSpeech (CC BY 4.0) requires attribution: "LibriSpeech ASR corpus, Panayotov et al.".
- YourTTS is CC BY-NC-ND. Kinvox uses it only to generate local test audio for a security
  evaluation; the model and its output are not distributed, sold or shipped with the product.
  A commercial evaluation pipeline should replace it with a permissively licensed cloner.
- The "dt" clips have no stated licence; they stay on the evaluation machine.
