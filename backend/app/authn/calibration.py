"""Operating thresholds, loaded from a JSON file written by scripts/evaluate.py.

Thresholds are never hard-coded in the engine. Each profile records how it was
derived (dataset, trial counts, target error rates) so a reviewer can tell a
measured operating point from a guess.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("calibration.json")


@dataclass
class Profile:
    speaker_accept: float  # similarity at/above which the voice "matches" (target FAR)
    speaker_reject: float  # similarity below which the voice "does not match" (target FRR)
    spoof_clear: float  # spoof score below which the clip is treated as not-synthetic
    spoof_flag: float  # spoof score at/above which the clip is reported as likely synthetic
    # May a low similarity be reported as "does not match"? Requires enough genuine trials
    # on this channel for the reject threshold's false-reject rate to mean something.
    speaker_reject_enabled: bool = True
    # May a high spoof score be reported as "possible AI voice"? Requires enough genuine
    # speech on this channel to bound false alarms (BPCER at spoof_flag).
    spoof_flag_reliable: bool = True
    # May a low spoof score be used to say "likely authentic"? Requires measured clone
    # acceptance on enough realistic clones of enrolled speakers. Toy TTS does not count.
    clone_resistance_validated: bool = False
    measured: dict = field(default_factory=dict)


@dataclass
class Calibration:
    version: str
    status: str  # "provisional" until validated on representative data
    quality: dict
    profiles: dict[str, Profile]
    provenance: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Calibration":
        raw = json.loads(Path(path or DEFAULT_PATH).read_text())
        return cls(
            version=raw["version"],
            status=raw["status"],
            quality=raw["quality"],
            profiles={name: Profile(**p) for name, p in raw["profiles"].items()},
            provenance=raw.get("provenance", {}),
        )
