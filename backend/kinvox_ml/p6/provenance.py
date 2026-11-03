"""Training-corpus provenance: COMMERCIAL_SAFE = true / false / unknown for every source and
every derivative.

Rule for a derivative (a generated clip, an augmented window, a trained model):
    commercial_safe(derivative) = min over all inputs (source audio, generator weights,
                                  reference audio, augmentation assets, text)
    with false < unknown < true.
"unknown" is never treated as true. The commercial Kinvox model must be trainable from
sources that are all "true"; anything else is a clearly labelled research experiment.

These are engineering judgements from the licence texts, not legal advice; the reasons are
recorded so a lawyer can check each one (docs/OPEN_SOURCE_INTEGRATIONS_PHASE6.md, Licensing).
"""

from __future__ import annotations

from dataclasses import dataclass

TRUE, UNKNOWN, FALSE = "true", "unknown", "false"
_ORDER = {FALSE: 0, UNKNOWN: 1, TRUE: 2}


@dataclass(frozen=True)
class Source:
    name: str
    kind: str          # corpus | generator | model | augmentation | text
    license: str
    commercial_safe: str
    reason: str
    attribution: str = ""


def S(name, kind, license, safe, reason, attribution=""):
    return Source(name, kind, license, safe, reason, attribution)


SOURCES: dict[str, Source] = {s.name: s for s in [
    # ---------------------------------------------------------------- genuine speech corpora
    S("vctk56", "corpus", "CC BY 4.0 (VCTK, via MS-SNSD clean_train)", TRUE, "attribution licence", "CSTR VCTK Corpus, University of Edinburgh"),
    S("librispeech", "corpus", "CC BY 4.0", TRUE, "attribution licence", "LibriSpeech (Panayotov et al.)"),
    S("speech_commands", "corpus", "CC BY 4.0", TRUE, "attribution licence", "Speech Commands v0.02 (Warden, Google)"),
    S("crema_d", "corpus", "ODbL 1.0 (database) + DbCL 1.0 (contents)", TRUE, "commercial use allowed with attribution; share-alike applies to the database, not to a trained model", "CREMA-D (Cao et al.)"),
    S("audiomnist", "corpus", "MIT", TRUE, "permissive", "AudioMNIST (Becker et al.)"),
    S("fsdd", "corpus", "CC BY-SA 4.0", TRUE, "attribution + share-alike on the dataset", "Free Spoken Digit Dataset"),
    S("voices", "corpus", "CC BY 4.0", TRUE, "attribution licence (distant replay recordings, room responses, distractor noise)", "VOiCES (Lab41 / SRI)"),
    S("ears", "corpus", "CC BY-NC 4.0", FALSE, "non-commercial: evaluation only, never training", "EARS (Richter et al., Meta)"),
    S("mssnsd_noise", "augmentation", "MIT repository; clips gathered from Freesound/DEMAND with mixed licences", UNKNOWN, "per-clip licences not recorded upstream"),
    S("voices_noise", "augmentation", "CC BY 4.0", TRUE, "VOiCES distractor recordings"),
    S("voices_rir", "augmentation", "CC BY 4.0", TRUE, "measured VOiCES room responses"),
    S("synthetic_rir", "augmentation", "generated (pyroomacoustics MIT)", TRUE, "simulated"),
    S("coloured_noise", "augmentation", "generated", TRUE, "simulated"),
    S("kinvox_text", "text", "written for Kinvox", TRUE, "own text"),
    # ---------------------------------------------------------------- generators (weights)
    S("yourtts", "generator", "CC BY-NC-ND 4.0 (weights)", FALSE, "running the model to make training data for a commercial product is itself commercial use of NC-licensed material; ND adds uncertainty for outputs"),
    S("pocket", "generator", "CC BY-NC 4.0 (ONNX export)", FALSE, "non-commercial"),
    S("zipvoice", "generator", "Apache-2.0 code; weights ship without a licence file and were trained on Emilia (CC BY-NC 4.0)", UNKNOWN, "weight licence not stated; NC training data"),
    S("supertonic", "generator", "MIT code; OpenRAIL-M weights", UNKNOWN, "commercial use permitted but with use-based restrictions whose application to detector training is not settled"),
    S("kokoro", "generator", "Apache-2.0", TRUE, "permissive weights"),
    S("kitten", "generator", "Apache-2.0", TRUE, "permissive weights"),
    S("matcha", "generator", "Apache-2.0 (icefall), LJSpeech public domain", TRUE, "permissive"),
    S("piper:en_US-lessac-medium", "generator", "Blizzard 2013 Lessac data licence", FALSE, "research licence"),
    S("piper:en_US-ryan-high", "generator", "CC BY-NC-SA 4.0 data", FALSE, "non-commercial"),
    S("piper:en_US-amy-low", "generator", "dataset licence 'see URL' (not stated)", UNKNOWN, "unstated"),
    S("piper:en_GB-alan-medium", "generator", "dataset licence 'see URL' (not stated)", UNKNOWN, "unstated"),
    S("piper:en_GB-jenny_dioco-medium", "generator", "Jenny dataset custom licence", UNKNOWN, "custom terms"),
    S("vctk_vits", "generator", "Apache-2.0 (Coqui), VCTK CC BY 4.0", TRUE, "permissive"),
    S("lj_vits", "generator", "Apache-2.0 (Coqui), LJSpeech public domain", TRUE, "permissive"),
    S("freevc", "generator", "MIT (Coqui model card), VCTK CC BY", TRUE, "permissive"),
    S("softvc", "generator", "MIT (bshall)", TRUE, "permissive"),
    S("knnvc", "generator", "MIT (bshall), WavLM MIT, LibriSpeech CC BY", TRUE, "permissive"),
    S("tortoise", "generator", "Apache-2.0 weights; training data undisclosed", TRUE, "weights licence is explicit"),
    S("urhythmic", "generator", "MIT (bshall)", TRUE, "permissive"),
    S("dac", "generator", "MIT (descript-audio-codec weights)", TRUE, "permissive"),
    S("vqmivc", "generator", "MIT (Wendison/VQMIVC code and GitHub-released weights), trained on VCTK (CC BY 4.0); ParallelWaveGAN MIT", TRUE, "permissive"),
    S("triaan_vc", "generator", "MIT (winddori2002/TriAAN-VC code and GitHub-released weights), VCTK (CC BY 4.0); CPC / ParallelWaveGAN MIT", TRUE, "permissive"),
    S("toucan", "generator", "Apache-2.0 (IMS-Toucan code and GitHub-released weights)", TRUE, "permissive"),
    S("coqui:tacotron2-DDC", "generator", "Apache-2.0, LJSpeech", TRUE, "permissive"),
    S("coqui:glow-tts", "generator", "MPL-2.0, LJSpeech", TRUE, "weak copyleft on code, not on outputs"),
    S("coqui:speedy-speech", "generator", "Apache-2.0, LJSpeech", TRUE, "permissive"),
    S("coqui:fast_pitch", "generator", "Apache-2.0, LJSpeech", TRUE, "permissive"),
    S("coqui:overflow", "generator", "Apache-2.0, LJSpeech", TRUE, "permissive"),
    S("coqui:neural_hmm", "generator", "Apache-2.0, LJSpeech", TRUE, "permissive"),
    S("coqui:capacitron", "generator", "Apache-2.0 model; trained on Blizzard 2013 (research licence)", UNKNOWN, "research-licensed training data"),
    S("coqui:cv-vits", "generator", "BSD-3-Clause, Common Voice CC0", TRUE, "permissive"),
    S("coqui:css10-vits", "generator", "BSD-3-Clause, CSS10 (LibriVox public domain)", TRUE, "permissive"),
    S("coqui:mai-vits", "generator", "BSD/Apache, M-AILABS", TRUE, "permissive"),
    S("coqui:vocoder-hifigan", "generator", "Apache-2.0", TRUE, "permissive"),
    S("coqui:vocoder-wavegrad", "generator", "MPL-2.0 / Apache-2.0", TRUE, "permissive"),
    S("coqui:vocoder-univnet", "generator", "Apache-2.0", TRUE, "permissive"),
    S("coqui:vocoder-melgan", "generator", "MPL-2.0 / MIT", TRUE, "permissive"),
    # ---------------------------------------------------------------- models inside Kinvox
    S("wavlm-large", "model", "MIT", TRUE, "permissive weights"),
    S("hubert-base (hubert-soft)", "model", "MIT", TRUE, "permissive weights"),
    S("whisper-base.en", "model", "MIT (OpenAI), ONNX export Apache-2.0 (sherpa-onnx)", TRUE, "permissive"),
    S("titanet-large", "model", "CC BY 4.0 (NVIDIA NeMo)", TRUE, "attribution"),
    S("resemblyzer", "model", "Apache-2.0", TRUE, "permissive"),
    S("aasist", "model", "MIT code; ASVspoof 2019 LA data (ODC-By)", TRUE, "attribution"),
    S("wespeaker-campplus-voxceleb", "model", "Apache-2.0 code; VoxCeleb (YouTube-derived)", UNKNOWN, "training-audio rights unclear"),
]}


def get(name: str) -> Source:
    key = name if name in SOURCES else name.split(":")[0]
    if key not in SOURCES:
        return Source(name, "unregistered", "unregistered", UNKNOWN, "not in the provenance registry")
    return SOURCES[key]


def combine(*states: str) -> str:
    return min(states, key=lambda s: _ORDER[s]) if states else UNKNOWN


def derivative(inputs: list[str]) -> dict:
    srcs = [get(n) for n in inputs]
    state = combine(*[s.commercial_safe for s in srcs])
    return {"commercial_safe": state, "inputs": {s.name: s.commercial_safe for s in srcs},
            "blocking": [s.name for s in srcs if s.commercial_safe != TRUE]}


def training_set_status(records: list[dict]) -> dict:
    """Aggregate status of a training set (records carry 'commercial_safe')."""
    states = [r.get("commercial_safe", UNKNOWN) for r in records]
    return {"commercial_safe": combine(*states) if states else UNKNOWN,
            "counts": {s: states.count(s) for s in (TRUE, UNKNOWN, FALSE)}}
