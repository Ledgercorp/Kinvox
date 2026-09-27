"""Operating thresholds, loaded from a JSON file written by scripts/eval_matching.py.

Thresholds are never hard-coded in the engine. Each profile records how it was
derived (dataset, trial counts, target error rates) so a reviewer can tell a
measured operating point from a guess.

File format v2 (v1 files from Phase 2 are converted on load):

  profiles.<channel>.speaker_accept / speaker_reject / speaker_reject_enabled
  profiles.<channel>.spoof.<detector>.clear / flag / flag_reliable
  profiles.<channel>.spoof_required        detectors that must all clear a clip
  profiles.<channel>.clone_resistance_validated   gate for "likely authentic"
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("calibration.json")


@dataclass
class SpoofThresholds:
    clear: float  # score below which the detector clears the clip
    flag: float  # score at/above which the detector flags it as synthetic
    # May a high score be reported as "possible AI voice"? Requires enough genuine speech
    # on this channel to bound false alarms (BPCER at flag).
    flag_reliable: bool = True


@dataclass
class Profile:
    speaker_accept: float  # similarity at/above which the voice "matches" (target FAR)
    speaker_reject: float  # similarity below which the voice "does not match" (target FRR)
    # May a low similarity be reported as "does not match"? Requires enough genuine trials
    # on this channel for the reject threshold's false-reject rate to mean something.
    speaker_reject_enabled: bool = True
    spoof: dict[str, SpoofThresholds] = field(default_factory=dict)  # keyed by detector name prefix
    spoof_required: list[str] = field(default_factory=list)  # all must clear for a clip to be "cleared"
    # May a low spoof score be used to say "likely authentic"? Requires measured clone
    # acceptance on enough realistic clones of enrolled speakers, on a frozen final set.
    clone_resistance_validated: bool = False
    measured: dict = field(default_factory=dict)

    # --- Phase 2 compatibility -------------------------------------------------
    @property
    def spoof_flag_reliable(self) -> bool:
        return any(t.flag_reliable for t in self.spoof.values())

    def thresholds_for(self, detector_name: str) -> SpoofThresholds | None:
        """Match a detector to its thresholds by name prefix (e.g. 'aasist' matches 'aasist-asvspoof2019la@a04c986')."""
        best = None
        for key, t in self.spoof.items():
            if detector_name == key or detector_name.startswith(key + "-") or detector_name.startswith(key + "@"):
                if best is None or len(key) > len(best[0]):
                    best = (key, t)
        return best[1] if best else None


@dataclass
class Calibration:
    version: str
    status: str  # "provisional" until validated on representative data
    quality: dict
    profiles: dict[str, Profile]
    provenance: dict = field(default_factory=dict)
    frozen: dict = field(default_factory=dict)  # set when a final held-out evaluation has been run against this file

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Calibration":
        raw = json.loads(Path(path or DEFAULT_PATH).read_text())
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> "Calibration":
        profiles = {}
        for name, p in raw["profiles"].items():
            p = dict(p)
            if "spoof" not in p:  # v1: single detector, thresholds at profile level
                p["spoof"] = {
                    "aasist": {
                        "clear": p.pop("spoof_clear"),
                        "flag": p.pop("spoof_flag"),
                        "flag_reliable": p.pop("spoof_flag_reliable", True),
                    }
                }
                p.setdefault("spoof_required", ["aasist"])
            p["spoof"] = {k: SpoofThresholds(**v) for k, v in p["spoof"].items()}
            profiles[name] = Profile(**p)
        return cls(
            version=raw["version"],
            status=raw["status"],
            quality=raw["quality"],
            profiles=profiles,
            provenance=raw.get("provenance", {}),
            frozen=raw.get("frozen", {}),
        )
