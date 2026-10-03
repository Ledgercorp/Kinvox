"""Challenge-response liveness: one signal, not proof.

The server issues a fresh random phrase; the family member asks the caller to
say it; the recording is transcribed locally (sherpa-onnx Whisper) and compared
with the phrase. A prerecorded clip cannot contain words chosen seconds ago.
A real-time voice-cloning system driven by the attacker can, so this is one
liveness signal among several. See THREAT_MODEL.md, "real-time clone".

Phrase design: 3 words from a 256-word list plus a 2-digit number, drawn with
`secrets`: 8 bits x 3 + ~6.5 bits = ~30.5 bits. Words are chosen to be
common, concrete, phonetically distinct and easy to say.
"""

import difflib
import re
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .evidence import CHALLENGE_ASR_FAILED, CHALLENGE_FAILED, CHALLENGE_PASSED, CHALLENGE_UNAVAILABLE

# 256 common, concrete, phonetically distinct English words. Whisper's language prior favours
# frequent words; rare ones ("goblet", "quill") were mis-recognised in testing.
WORDS = (
    "apple bridge candle dragon eagle forest garden hammer island jacket kitchen ladder market needle ocean pencil "
    "rabbit river school table tiger window yellow doctor basket button camera dinner engine father flower "
    "guitar honey hotel jungle letter lemon monkey mother morning number orange paper parrot pepper picture "
    "planet pocket police potato rocket salad silver sister summer sunday sugar teacher ticket tomato tower "
    "turtle water winter woman baby ball bank bath bird boat book boot bottle box bread brother car card cat "
    "chair cheese child church city cloud coat coffee corner country cow cup dog door dress egg farm field "
    "finger fire fish floor food foot fork friend game girl glass gold grass green hand hat head heart hill "
    "horse house king lake lamp leg light lion lunch milk money moon mouth music nose office page park "
    "party phone plate rain ring road room rose salt sand sea shirt shoe shop sky snow sock spoon star "
    "station stone street sun tea tooth train tree truck village wall watch wheel wife wind wood yard "
    "zoo airport animal answer army arrow autumn beach bedroom bicycle blanket bottom branch breakfast "
    "butter cabin carpet castle cattle circle clock college cotton cousin desert diamond dollar "
    "doorbell driver elbow evening family feather fence festival football garage giant grandma grandpa "
    "hospital husband jelly kettle kingdom knife ladder library machine magnet meadow mirror mountain "
    "museum napkin nurse onion palace pillow pirate pizza puppy puzzle queen radio ribbon robot saddle "
    "sailor sandwich scarf shadow sheep shower singer soldier spider spring square stable "
    "ticket tunnel valley wagon whistle zebra pumpkin rainbow"
).split()
WORDS = tuple(dict.fromkeys(WORDS))  # de-duplicate
assert len(WORDS) >= 256, len(WORDS)
WORDS = WORDS[:256]  # exactly 256 words: 8 bits each

NUMBER_WORDS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
TENS = {v: k for k, v in NUMBER_WORDS.items() if v >= 20}
ONES = {v: k for k, v in NUMBER_WORDS.items() if 0 < v < 20 and k != "oh"}


def new_phrase() -> str:
    words = [WORDS[secrets.randbelow(len(WORDS))] for _ in range(3)]
    while len(set(words)) < 3:
        words = [WORDS[secrets.randbelow(len(WORDS))] for _ in range(3)]
    return " ".join(words + [str(10 + secrets.randbelow(90))])


def number_to_words(n: int) -> str:
    if n < 20:
        return ONES.get(n, "zero")
    tens, ones = n // 10 * 10, n % 10
    return TENS[tens] + (" " + ONES[ones] if ones else "")


def normalise(text: str) -> list[str]:
    """Lowercase, strip punctuation, collapse number words to digit strings, split.

    "forty-seven" and "47" both become "47"; "twenty" alone becomes "20".
    """
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    out: list[str] = []
    pending: int | None = None  # a tens word waiting for a possible ones word
    for tok in text.split():
        if tok in NUMBER_WORDS:
            v = NUMBER_WORDS[tok]
            if pending is not None and 0 < v < 10:
                out.append(str(pending + v))
                pending = None
                continue
            if pending is not None:
                out.append(str(pending))
                pending = None
            if v >= 20:
                pending = v
            else:
                out.append(str(v))
        else:
            if pending is not None:
                out.append(str(pending))
                pending = None
            out.append(tok)
    if pending is not None:
        out.append(str(pending))
    return out


def _word_similarity(a: str, b: str) -> float:
    if a.isdigit() and b.isdigit():
        # "74" heard as "874" or "2074": the expected digits appear as a run inside the recognised number.
        # Require at least two expected digits so a sum answer like "7" does not match "17"
        # ("seventeen"): substring containment is only for multi-digit Whisper gluing.
        return 1.0 if a == b else (0.8 if len(a) >= 2 and a in b else 0.0)
    return difflib.SequenceMatcher(None, a, b).ratio()


def match_score(expected: str, recognized: str) -> tuple[float, dict]:
    """Fraction of expected tokens found, in order, in the recognised speech.

    Tolerates recognition slips (a token counts if a recognised word is >= 0.75
    similar to it) and extra words around the phrase. Returns (score, detail).
    """
    exp = normalise(expected)
    rec = normalise(recognized)
    if not exp:
        return 0.0, {"expected_tokens": exp, "recognized_tokens": rec, "matched": []}
    matched, pos = [], 0
    for tok in exp:
        best, best_i = 0.0, None
        for i in range(pos, len(rec)):
            s = _word_similarity(tok, rec[i])
            if s > best:
                best, best_i = s, i
                if s == 1.0:
                    break
        if best >= 0.75 and best_i is not None:
            matched.append((tok, rec[best_i], round(best, 2)))
            pos = best_i + 1
    return len(matched) / len(exp), {"expected_tokens": exp, "recognized_tokens": rec, "matched": matched}


@dataclass
class Transcript:
    available: bool
    text: str | None = None
    detail: str | None = None


class SpeechRecognizer(Protocol):
    name: str
    version: str | None
    hash: str | None
    available: bool

    def transcribe(self, wav16k: np.ndarray) -> Transcript: ...


class UnavailableRecognizer:
    name = "none"
    version = None
    hash = None
    available = False

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def transcribe(self, wav16k: np.ndarray) -> Transcript:
        return Transcript(False, detail=self.reason)


class FakeRecognizer:
    """Test stand-in: returns a fixed transcript."""

    name = "fake-asr"
    version = "test"
    hash = "fake"
    available = True

    def __init__(self, text: str | None = "") -> None:
        self.text = text

    def transcribe(self, wav16k: np.ndarray) -> Transcript:
        if self.text is None:
            return Transcript(False, detail="fake asr error")
        return Transcript(True, self.text)


class WhisperRecognizer:
    """sherpa-onnx Whisper (int8 ONNX). Weights are pinned in registry.py."""

    available = True

    def __init__(self, variant: str = "whisper-tiny.en", threads: int = 2) -> None:
        import sherpa_onnx

        from .registry import artifact

        self.artifact = artifact(variant)
        self.hash = self.artifact.verify()  # the tarball; the extracted ONNX files sit next to it
        self.name = variant
        self.version = self.artifact.version
        size = variant.split("-", 1)[1]  # tiny.en / base.en
        d = self.artifact.path.parent / f"sherpa-onnx-whisper-{size}"
        if not d.exists():
            import tarfile

            with tarfile.open(self.artifact.path) as tf:
                tf.extractall(self.artifact.path.parent, filter="data")
        self._rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(d / f"{size}-encoder.int8.onnx"),
            decoder=str(d / f"{size}-decoder.int8.onnx"),
            tokens=str(d / f"{size}-tokens.txt"),
            num_threads=threads,
            language="en",
            task="transcribe",
        )
        self._lock = threading.Lock()

    def transcribe(self, wav16k: np.ndarray) -> Transcript:
        if len(wav16k) < 1600:
            return Transcript(True, "")
        with self._lock:
            s = self._rec.create_stream()
            s.accept_waveform(16000, wav16k.astype(np.float32))
            self._rec.decode_stream(s)
            return Transcript(True, s.result.text.strip())


def load_recognizer(kind: str, threads: int = 2) -> SpeechRecognizer:
    if kind == "fake":
        return FakeRecognizer()
    if kind == "none":
        return UnavailableRecognizer("ASR disabled by configuration")
    try:
        return WhisperRecognizer(kind, threads)
    except Exception as exc:  # missing tarball, bad hash, onnxruntime error: fail closed
        return UnavailableRecognizer(f"{kind} failed to load: {exc}")


PASS_THRESHOLD = 0.75  # 3 of the 4 tokens (three words plus the number)


@dataclass
class ChallengeCheck:
    status: str
    match_score: float | None
    recognized_text: str | None
    detail: dict


def check_response(recognizer: SpeechRecognizer, phrase: str, wav16k: np.ndarray) -> ChallengeCheck:
    """Transcribe and compare. Distinguishes ASR failure from a wrong response."""
    if not recognizer.available:
        return ChallengeCheck(CHALLENGE_UNAVAILABLE, None, None, {"reason": getattr(recognizer, "reason", "unavailable")})
    try:
        t = recognizer.transcribe(wav16k)
    except Exception as exc:
        return ChallengeCheck(CHALLENGE_ASR_FAILED, None, None, {"reason": f"{type(exc).__name__}: {exc}"})
    if not t.available:
        return ChallengeCheck(CHALLENGE_ASR_FAILED, None, None, {"reason": t.detail})
    words = normalise(t.text or "")
    if len(words) < 2:
        # Nothing usable heard: a recognition failure, not evidence the caller refused.
        return ChallengeCheck(CHALLENGE_ASR_FAILED, 0.0, t.text, {"reason": "too little speech recognised"})
    score, detail = match_score(phrase, t.text)
    status = CHALLENGE_PASSED if score >= PASS_THRESHOLD else CHALLENGE_FAILED
    return ChallengeCheck(status, round(score, 3), t.text, detail)
