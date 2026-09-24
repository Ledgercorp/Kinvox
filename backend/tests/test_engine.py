"""AuthenticationEngine and decision-policy tests (fake speaker model and fake detector)."""

import numpy as np
import pytest

from app.authn.antispoof import FakeDetector, SpoofResult, UnavailableDetector
from app.authn.calibration import Calibration, Profile
from app.authn.channel import add_noise, telephone
from app.authn.engine import (
    COULD_NOT_VERIFY,
    LIKELY_AUTHENTIC,
    NO_MATCH,
    POOR_AUDIO,
    POSSIBLE_AI_VOICE,
    AuthenticationEngine,
    VoiceprintRef,
    decide,
)
from app.authn.quality import AudioQuality
from app.voice import FakeEmbedder

from .conftest import voice_like

CAL_PATH = "tests/calibration_test.json"
PROFILE = Profile(speaker_accept=0.9, speaker_reject=0.5, spoof_clear=0.3, spoof_flag=0.7, clone_resistance_validated=True)


def q(level="good", issues=(), channel="wideband"):
    return AudioQuality(5, 4, 30, 0, 0.04, channel=channel, level=level, issues=list(issues))


def ok_spoof(p=0.05):
    return SpoofResult(available=True, probability=p, max_window=p, windows=1)


# --- pure decision policy -------------------------------------------------------


def test_match_and_clean_spoof_is_likely_authentic_with_caveats():
    d = decide(q(), PROFILE, 0.95, ok_spoof(), "provisional")
    assert d.outcome == LIKELY_AUTHENTIC and d.confidence == "moderate"
    assert {"replay_not_assessed", "calibration_provisional"} <= set(d.reasons)


def test_strong_match_that_looks_synthetic_is_never_authentic():
    d = decide(q(), PROFILE, 0.99, ok_spoof(0.95), "validated")
    assert d.outcome == POSSIBLE_AI_VOICE
    assert "voice_resembles_claimed_person" in d.reasons and "synthetic_speech_detected" in d.reasons


def test_spoof_grey_zone_blocks_authentic():
    d = decide(q(), PROFILE, 0.95, ok_spoof(0.5), "validated")
    assert d.outcome == COULD_NOT_VERIFY and "spoof_score_inconclusive" in d.reasons


def test_detector_unavailable_fails_closed():
    d = decide(q(), PROFILE, 0.99, SpoofResult(available=False), "validated")
    assert d.outcome == COULD_NOT_VERIFY and "spoof_check_unavailable" in d.reasons


def test_detector_unreliable_on_channel_fails_closed():
    prof = Profile(0.9, 0.5, 0.3, 0.7, spoof_flag_reliable=False, clone_resistance_validated=True)
    d = decide(q(channel="narrowband"), prof, 0.99, ok_spoof(0.99), "validated")
    # Not trusted here, so neither "authentic" nor "AI" can be claimed from it.
    assert d.outcome == COULD_NOT_VERIFY and "spoof_check_unreliable_on_channel" in d.reasons


def test_unvalidated_clone_resistance_never_says_authentic_but_can_flag():
    prof = Profile(0.9, 0.5, 0.3, 0.7, spoof_flag_reliable=True, clone_resistance_validated=False)
    d = decide(q(), prof, 0.99, ok_spoof(0.01), "provisional")
    assert d.outcome == COULD_NOT_VERIFY
    assert {"clone_detection_unvalidated", "voice_resembles_claimed_person"} <= set(d.reasons)
    assert decide(q(), prof, 0.99, ok_spoof(0.9), "provisional").outcome == POSSIBLE_AI_VOICE
    assert decide(q(), prof, 0.1, ok_spoof(0.01), "provisional").outcome == NO_MATCH


def test_speaker_grey_zone_and_mismatch():
    assert decide(q(), PROFILE, 0.7, ok_spoof(), "validated").outcome == COULD_NOT_VERIFY
    d = decide(q(), PROFILE, 0.2, ok_spoof(), "validated")
    assert d.outcome == NO_MATCH and d.confidence == "none"


def test_mismatch_needs_enough_calibration_data():
    prof = Profile(0.9, 0.5, 0.3, 0.7, speaker_reject_enabled=False, clone_resistance_validated=True)
    d = decide(q(), prof, 0.1, ok_spoof(), "validated")
    assert d.outcome == COULD_NOT_VERIFY and "voice_does_not_appear_to_match" in d.reasons


def test_poor_and_degraded_audio():
    assert decide(q("poor", ["insufficient_speech"]), PROFILE, None, ok_spoof(), "validated").outcome == POOR_AUDIO
    d = decide(q("degraded", ["noisy"]), PROFILE, 0.95, ok_spoof(), "validated")
    assert d.outcome == COULD_NOT_VERIFY and "audio_quality_degraded" in d.reasons
    # A low score on noisy audio is not trusted enough to say "does not match".
    d = decide(q("degraded", ["noisy"]), PROFILE, 0.2, ok_spoof(), "validated")
    assert d.outcome == COULD_NOT_VERIFY and "voice_does_not_appear_to_match" in d.reasons


def test_uncalibrated_channel_cannot_be_authentic():
    d = decide(q(channel="unknown"), None, 0.99, ok_spoof(), "validated")
    assert d.outcome == COULD_NOT_VERIFY and "channel_uncalibrated" in d.reasons


def test_synthetic_overrides_mismatch():
    assert decide(q(), PROFILE, 0.1, ok_spoof(0.9), "validated").outcome == POSSIBLE_AI_VOICE


# --- engine end to end with fake models -------------------------------------------


@pytest.fixture
def engine():
    return AuthenticationEngine(FakeEmbedder(), FakeDetector(), Calibration.load(CAL_PATH), 8.0, 2.0)


def enroll(engine, f0=140):
    r = engine.enroll(voice_like(f0, 12), 16000)
    assert r.accepted, r.reasons
    return VoiceprintRef(r.wideband, r.narrowband, engine.speaker.name)


def test_enroll_produces_wide_and_narrow_references(engine):
    r = engine.enroll(voice_like(140, 12), 16000)
    assert r.accepted and r.wideband is not None and r.narrowband is not None
    assert r.evidence["enrolled_channel"] == "wideband"


def test_enroll_rejects_synthetic_noisy_and_unavailable(engine):
    engine.detector.fn = lambda w: 0.95
    assert engine.enroll(voice_like(140, 12), 16000).reasons == ["synthetic_speech_detected"]
    engine.detector.fn = lambda w: 0.02
    assert not engine.enroll(add_noise(voice_like(140, 12), 3), 16000).accepted
    engine.detector = UnavailableDetector("missing")
    assert engine.enroll(voice_like(140, 12), 16000).reasons == ["spoof_check_unavailable"]


def test_verify_evidence_object(engine):
    vp = enroll(engine)
    ev = engine.verify(voice_like(140, 4, seed=1), 16000, vp)
    assert ev["decision"] == LIKELY_AUTHENTIC
    for key in ("speaker", "spoof", "audio_quality", "channel_classification", "replay", "models", "calibration",
                "decision_reasons", "authentication_confidence"):
        assert key in ev
    assert ev["speaker"]["profile"] == "wideband" and ev["speaker"]["accept_threshold"] == 0.9
    assert ev["spoof"]["flag_threshold"] == 0.7 and ev["replay"]["assessed"] is False
    assert ev["models"]["antispoof"] == "fake-antispoof"


def test_verify_clone_of_enrolled_voice_is_flagged(engine):
    vp = enroll(engine)
    engine.detector.fn = lambda w: 0.9  # identical voice, but the detector thinks it's synthetic
    ev = engine.verify(voice_like(140, 4, seed=1), 16000, vp)
    assert ev["decision"] == POSSIBLE_AI_VOICE
    assert ev["speaker"]["similarity"] >= 0.9


def test_verify_telephone_clip_uses_narrowband_reference(engine):
    vp = enroll(engine)
    ev = engine.verify(telephone(voice_like(140, 4, seed=1)), 16000, vp)
    assert ev["channel_classification"] == "narrowband"
    assert ev["speaker"]["comparison"] == "narrowband" and ev["decision"] == LIKELY_AUTHENTIC


def test_verify_telephone_clip_against_legacy_voiceprint(engine):
    vp = enroll(engine)
    legacy = VoiceprintRef(vp.wideband, None, vp.model)  # Phase-1 voiceprint: no narrowband reference
    ev = engine.verify(telephone(voice_like(140, 4, seed=1)), 16000, legacy)
    assert ev["decision"] == COULD_NOT_VERIFY and "voiceprint_missing_for_channel" in ev["decision_reasons"]


def test_verify_poor_audio_skips_models(engine):
    vp = enroll(engine)
    calls = []
    engine.detector.fn = lambda w: calls.append(1) or 0.0
    ev = engine.verify(voice_like(140, 1.0), 16000, vp)
    assert ev["decision"] == POOR_AUDIO and "insufficient_speech" in ev["decision_reasons"]
    assert calls == []


def test_verify_outdated_model(engine):
    vp = enroll(engine)
    ev = engine.verify(voice_like(140, 4, seed=1), 16000, VoiceprintRef(vp.wideband, vp.narrowband, "old-model"))
    assert ev["decision"] == COULD_NOT_VERIFY and "voiceprint_model_outdated" in ev["decision_reasons"]


def test_verify_resamples_other_rates(engine):
    import librosa

    vp = enroll(engine)
    wav44 = librosa.resample(voice_like(140, 4, seed=1), orig_sr=16000, target_sr=44100)
    assert engine.verify(wav44, 44100, vp)["decision"] == LIKELY_AUTHENTIC


def test_calibration_file_shipped_with_app_loads():
    cal = Calibration.load()
    assert cal.status in ("provisional", "validated")
    assert {"wideband", "narrowband"} <= set(cal.profiles)
    assert "targets" in cal.provenance


def test_aasist_real_inference_if_weights_present():
    from pathlib import Path

    from app.authn.antispoof import AasistDetector

    weights = Path(__file__).resolve().parents[1] / "models" / "AASIST.pth"
    if not weights.exists():
        pytest.skip("AASIST weights not downloaded (python -m scripts.fetch_models)")
    det = AasistDetector(weights, threads=2)
    r = det.score(np.zeros(16000, dtype=np.float32) + 1e-4 * np.random.default_rng(0).standard_normal(16000).astype(np.float32))
    assert r.available and 0.0 <= r.probability <= 1.0 and r.windows == 1
    long = det.score(np.random.default_rng(1).standard_normal(16000 * 60).astype(np.float32) * 0.01)
    assert long.windows == det.MAX_WINDOWS
