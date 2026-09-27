"""Replay detection interface.

A replay attack plays a recording of the real person (or of a clone) into the
call. No general replay detector with defensible evidence is deployed; see
docs/REPLAY.md for what was investigated. The interface exists so the engine
can already distinguish three states, and so a detector can be added and
evaluated without touching the decision policy:

  REPLAY_CLEAR      a detector ran, is calibrated for this channel, and saw no replay
  REPLAY_SUSPECTED  a detector ran and flagged the clip
  REPLAY_UNKNOWN    no detector, not calibrated, or it failed. Never treated as CLEAR.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .evidence import REPLAY_UNKNOWN


@dataclass
class ReplayResult:
    status: str  # REPLAY_CLEAR | REPLAY_SUSPECTED | REPLAY_UNKNOWN
    score: float | None = None
    detail: str | None = None


class ReplayDetector(Protocol):
    name: str
    version: str | None
    hash: str | None
    available: bool

    def check(self, wav16k: np.ndarray, channel: str, context: dict) -> ReplayResult: ...


class NoReplayDetector:
    """Always UNKNOWN. This is the deployed state until a detector passes evaluation."""

    name = "none"
    version = None
    hash = None
    available = False

    def check(self, wav16k: np.ndarray, channel: str, context: dict) -> ReplayResult:
        return ReplayResult(REPLAY_UNKNOWN, detail="no replay detector deployed")


class FakeReplayDetector:
    """Test stand-in returning a fixed status."""

    name = "fake-replay"
    version = "test"
    hash = "fake"
    available = True

    def __init__(self, status: str = REPLAY_UNKNOWN, score: float | None = None) -> None:
        self.status, self.score = status, score

    def check(self, wav16k: np.ndarray, channel: str, context: dict) -> ReplayResult:
        return ReplayResult(self.status, self.score)
