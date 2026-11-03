"""Streaming call-risk model (interpretable, deterministic).

Input: a call as a sequence of consecutive analysis windows (e.g. 2 s windows, 1 s hop), each
with a calibrated spoof log-likelihood ratio llr_t (from the frozen fused countermeasure).

Evidence accumulation (CUSUM form of a sequential probability ratio test):
    C_t = max(0, C_{t-1} + llr_t - drift)
drift > 0 makes isolated anomalous windows decay back to 0; sustained evidence grows.

States, with hysteresis and persistence:
    NORMAL -> WATCH        when C_t >= a_watch
    WATCH  -> SUSPICIOUS   when C_t >= a_susp for `persist` consecutive windows
    SUSPICIOUS -> HIGH_RISK when C_t >= a_high AND at least `min_high_windows` windows have been
                           analysed AND the last `persist` windows were all >= a_susp
    down-steps happen only when C_t falls below (threshold - hysteresis) of the current state.
One anomalous window can raise WATCH at most; it can never produce HIGH_RISK.

Escalation needs SUSTAINED evidence, not just a high accumulator. Measured 2026-09-26: with
escalation keyed on the accumulator alone, injecting one clipped extreme window into a genuine call
drove 6 of 93 calls to HIGH_RISK - the spike lifted C_t past a_high by itself and ordinary following
windows kept it above a_susp, satisfying `persist` on borrowed evidence. Two structural bounds fix
this, and both only make escalation HARDER (spec compliance, not threshold tuning):
    max_step   one window may add at most a_high / min_high_windows to the accumulator, so reaching
               HIGH_RISK needs at least min_high_windows windows of evidence by construction;
    sup        SUSPICIOUS and HIGH_RISK also need a run of consecutive windows whose OWN llr exceeds
               support_llr, which resets on the first non-supporting window.

Metrics (per call): time to first WATCH / SUSPICIOUS / HIGH_RISK; for attacks, seconds the call
stays below SUSPICIOUS ("seconds fooled"); for genuine calls, warning events (entries into
SUSPICIOUS or above) per call and per minute, and WATCH blips.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

STATES = ("NORMAL", "WATCH", "SUSPICIOUS", "HIGH_RISK")


@dataclass(frozen=True)
class StreamParams:
    drift: float = 1.0
    a_watch: float = 2.0
    a_susp: float = 4.0
    a_high: float = 8.0
    hysteresis: float = 1.0
    persist: int = 2
    min_high_windows: int = 3
    hop_seconds: float = 1.0
    window_seconds: float = 2.0
    llr_clip: float = 6.0          # bounds any single window's contribution
    support_llr: float = 0.0       # a window "supports" spoof when its own clipped llr exceeds this

    @property
    def max_step(self) -> float:
        """Most any ONE window may add to the accumulator: a_high / min_high_windows. Reaching
        HIGH_RISK therefore needs at least min_high_windows windows of evidence, by construction."""
        return self.a_high / max(1, self.min_high_windows)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trace:
    states: list[str] = field(default_factory=list)
    cusum: list[float] = field(default_factory=list)


def run(llrs, p: StreamParams) -> Trace:
    c, state, above, sup = 0.0, 0, 0, 0
    tr = Trace()
    for t, l in enumerate(np.asarray(llrs, float)):
        l = float(np.clip(l, -p.llr_clip, p.llr_clip))
        c = max(0.0, c + min(l - p.drift, p.max_step))      # bounded single-window gain
        above = above + 1 if c >= p.a_susp else 0
        sup = sup + 1 if l > p.support_llr else 0     # consecutive windows carrying their OWN evidence
        thr_up = (p.a_watch, p.a_susp, p.a_high)
        # up
        if state == 0 and c >= p.a_watch:
            state = 1
        if state == 1 and above >= p.persist and sup >= p.persist:
            state = 2
        if state == 2 and c >= p.a_high and t + 1 >= p.min_high_windows and above >= p.persist and sup >= p.min_high_windows:
            state = 3
        # down (hysteresis)
        while state > 0 and c < thr_up[state - 1] - p.hysteresis:
            state -= 1
        tr.states.append(STATES[state])
        tr.cusum.append(round(c, 4))
    return tr


def first_time(states: list[str], level: str, p: StreamParams) -> float | None:
    k = STATES.index(level)
    for t, s in enumerate(states):
        if STATES.index(s) >= k:
            return round(t * p.hop_seconds + p.window_seconds, 3)  # decision available at the end of window t
    return None


def call_metrics(states: list[str], p: StreamParams, attack: bool) -> dict:
    dur = len(states) * p.hop_seconds + (p.window_seconds - p.hop_seconds)
    m = {"duration_s": round(dur, 3),
         "t_watch": first_time(states, "WATCH", p), "t_suspicious": first_time(states, "SUSPICIOUS", p),
         "t_high_risk": first_time(states, "HIGH_RISK", p)}
    if attack:
        m["seconds_fooled"] = m["t_suspicious"] if m["t_suspicious"] is not None else dur
        m["detected"] = m["t_suspicious"] is not None
    else:
        idx = [STATES.index(s) for s in states]
        warn = sum(1 for a, b in zip([0] + idx, idx) if a < 2 <= b)
        blips = sum(1 for a, b in zip([0] + idx, idx) if a < 1 <= b)
        m.update({"warning_events": warn, "watch_events": blips, "warnings_per_min": round(warn / (dur / 60.0), 4),
                  "max_state": STATES[max(idx) if idx else 0]})
    return m


def fit_params(genuine_llr_calls: list[np.ndarray], attack_llr_calls: list[np.ndarray], budget_warnings_per_call: float,
               base: StreamParams = StreamParams()) -> tuple[StreamParams, dict]:
    """Choose (drift, a_susp) on CALIBRATION calls: among settings whose mean warning events per
    genuine call is within budget, take the one with the shortest median time to SUSPICIOUS on
    attack calls. Everything else stays at the predeclared defaults."""
    best, best_key, table = None, None, []
    for drift in (0.5, 1.0, 1.5, 2.0):
        for a_susp in (2.0, 3.0, 4.0, 6.0, 8.0, 12.0):
            p = StreamParams(**{**base.to_dict(), "drift": drift, "a_susp": a_susp, "a_watch": a_susp / 2, "a_high": 2 * a_susp})
            gw = np.mean([call_metrics(run(c, p).states, p, False)["warning_events"] for c in genuine_llr_calls]) if genuine_llr_calls else 0.0
            ts = [call_metrics(run(c, p).states, p, True) for c in attack_llr_calls]
            det = np.mean([m["detected"] for m in ts]) if ts else 0.0
            med = float(np.median([m["seconds_fooled"] for m in ts])) if ts else float("inf")
            table.append({"drift": drift, "a_susp": a_susp, "genuine_warnings_per_call": round(float(gw), 4), "attack_detected": round(float(det), 4),
                          "median_seconds_fooled": med})
            if gw <= budget_warnings_per_call:
                key = (-det, med)
                if best_key is None or key < best_key:
                    best, best_key = p, key
    return (best or StreamParams(**{**base.to_dict(), "a_susp": 1e9, "a_watch": 1e9, "a_high": 1e9})), {"grid": table}
