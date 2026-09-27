"""AuthenticationEngine v2 and decision-policy tests (fake speaker model, fake detectors)."""

import numpy as np
import pytest

from app.authn.antispoof import FakeDetector, UnavailableDetector
from app.authn.calibration import Calibration, Profile, SpoofThresholds
from app.authn.channel import add_noise, telephone
from app.authn.engine import (
    CONSENSUS_CLEARED,
    CONSENSUS_FLAGGED,
    CONSENSUS_INCONCLUSIVE,
    CONSENSUS_UNAVAILABLE,
    COULD_NOT_VERIFY,
    LIKELY_AUTHENTIC,
    NO_MATCH,
    POOR_AUDIO,
    POSSIBLE_AI_VOICE,
    AuthenticationEngine,
    ChallengeInput,
    SpoofConsensus,
    VoiceprintRef,
    decide,
    spoof_consensus,
)
from app.authn.evidence import (
    CHALLENGE_ASR_FAILED,
    CHALLENGE_FAILED,
    CHALLENGE_NOT_REQUESTED,
    CHALLENGE_PASSED,
    OK,
    REPLAY_CLEAR,
    REPLAY_SUSPECTED,
    REPLAY_UNKNOWN,
    UNAVAILABLE,
    SignalEvidence,
)
from app.authn.quality import AudioQuality
from app.authn.replay import FakeReplayDetector, ReplayResult
from app.voice import FakeEmbedder

from .conftest import voice_like

CAL_PATH = "tests/calibration_test.json"


def profile(**kw) -> Profile:
    base = dict(
        speaker_accept=0.9, speaker_reject=0.5,
        spoof={"a": SpoofThresholds(0.3, 0.7), "b": SpoofThresholds(0.3, 0.7)},
        spoof_required=["a", "b"], clone_resistance_validated=True,
    )
    base.update(kw)
    return Profile(**base)


PROFILE = profile()


def q(level="good", issues=(), channel="wideband"):
    return AudioQuality(5, 4, 30, 0, 0.04, channel=channel, level=level, issues=list(issues))


def ev(name, score, status=OK, independent=(), lineage=None):
    lin = lineage or {"model_family": "aasist", "representation_family": "raw-waveform-sinc", "training_dataset_family": "asvspoof2019-la"}
    if independent:  # a detector from a different family
        lin = {"model_family": "ssl", "representation_family": "ssl-wav2vec2", "training_dataset_family": "asvspoof2021-df"}
    return SignalEvidence("spoof", name, "v", "h", status, score=score, detail={"lineage": lin})


CLEARED = SpoofConsensus(CONSENSUS_CLEARED, cleared_by=["a", "b"])
FLAGGED = SpoofConsensus(CONSENSUS_FLAGGED, flagged_by=["a"])
GREY = SpoofConsensus(CONSENSUS_INCONCLUSIVE)
MISSING = SpoofConsensus(CONSENSUS_UNAVAILABLE, missing=["a"])
CLEAR = ReplayResult(REPLAY_CLEAR, 0.1)
UNKNOWN = ReplayResult(REPLAY_UNKNOWN)
SUSPECT = ReplayResult(REPLAY_SUSPECTED, 0.9)
PASSED = ChallengeInput(CHALLENGE_PASSED, "c1", 0.95)
NOCHAL = ChallengeInput()


def d(quality=None, prof=PROFILE, score=0.95, cons=CLEARED, replay=CLEAR, chal=PASSED, status="validated", extra=None):
    return decide(quality or q(), prof, score, cons, replay, chal, status, extra)


# --- spoof consensus ------------------------------------------------------------------


def test_consensus_all_required_cleared():
    c = spoof_consensus([ev("a", 0.1), ev("b", 0.2)], PROFILE)
    assert c.status == CONSENSUS_CLEARED and sorted(c.cleared_by) == ["a", "b"]


def test_consensus_any_flag_wins_even_if_other_cleared():
    c = spoof_consensus([ev("a", 0.95), ev("b", 0.05)], PROFILE)
    assert c.status == CONSENSUS_FLAGGED and c.flagged_by == ["a"] and c.independent_flag is False


def test_consensus_independent_flag_recorded():
    c = spoof_consensus([ev("a", 0.95), ev("b", 0.95, independent=True)], PROFILE)
    assert c.status == CONSENSUS_FLAGGED and c.independent_flag is True


def test_two_aasist_variants_are_one_vote():
    from app.authn.engine import independent_families

    same = [ev("a", 0.95), ev("b", 0.95)]  # both aasist lineage
    assert spoof_consensus(same, PROFILE).independent_flag is False
    assert independent_families(same) == 1
    assert independent_families([ev("a", 0.1), ev("b", 0.1, independent=True)]) == 2


def test_consensus_grey_zone_is_inconclusive():
    assert spoof_consensus([ev("a", 0.5), ev("b", 0.1)], PROFILE).status == CONSENSUS_INCONCLUSIVE


def test_consensus_missing_required_detector_is_unavailable_but_others_can_still_flag():
    assert spoof_consensus([ev("a", 0.1), ev("b", None, UNAVAILABLE)], PROFILE).status == CONSENSUS_UNAVAILABLE
    assert spoof_consensus([ev("a", 0.95), ev("b", None, UNAVAILABLE)], PROFILE).status == CONSENSUS_FLAGGED


def test_consensus_unreliable_flag_threshold_cannot_flag():
    p = profile(spoof={"a": SpoofThresholds(0.3, 0.7, flag_reliable=False)}, spoof_required=["a"])
    assert spoof_consensus([ev("a", 0.99)], p).status == CONSENSUS_INCONCLUSIVE


def test_consensus_uncalibrated_channel():
    assert spoof_consensus([ev("a", 0.1)], None).status == "uncalibrated"


def test_consensus_optional_detector_can_flag_but_is_not_needed_to_clear():
    p = profile(spoof_required=["a"])
    assert spoof_consensus([ev("a", 0.1), ev("b", None, UNAVAILABLE)], p).status == CONSENSUS_CLEARED
    assert spoof_consensus([ev("a", 0.1), ev("b", 0.95)], p).status == CONSENSUS_FLAGGED


# --- pure decision policy -------------------------------------------------------------


def test_everything_present_is_likely_authentic():
    r = d()
    assert r.outcome == LIKELY_AUTHENTIC and r.blocking == []
    assert {"challenge_passed", "replay_clear", "no_synthetic_speech_detected"} <= set(r.reasons)


def test_provisional_calibration_is_noted():
    assert "calibration_provisional" in d(status="provisional").reasons


def test_strong_match_that_looks_synthetic_is_never_authentic():
    r = d(score=0.99, cons=FLAGGED)
    assert r.outcome == POSSIBLE_AI_VOICE and "voice_resembles_claimed_person" in r.reasons


def test_synthetic_overrides_mismatch_and_replay():
    assert d(score=0.1, cons=FLAGGED, replay=SUSPECT).outcome == POSSIBLE_AI_VOICE


@pytest.mark.parametrize("cons,reason", [(GREY, "spoof_score_inconclusive"), (MISSING, "spoof_check_unavailable"),
                                         (SpoofConsensus("uncalibrated"), "spoof_check_uncalibrated")])
def test_spoof_not_cleared_blocks(cons, reason):
    r = d(cons=cons)
    assert r.outcome == COULD_NOT_VERIFY and reason in r.blocking


def test_replay_unknown_never_counts_as_clear():
    r = d(replay=UNKNOWN)
    assert r.outcome == COULD_NOT_VERIFY and "replay_not_assessed" in r.blocking


def test_replay_suspected_blocks_and_is_explained():
    r = d(replay=SUSPECT)
    assert r.outcome == COULD_NOT_VERIFY and "replay_suspected" in r.blocking and "possible_replayed_recording" in r.reasons


@pytest.mark.parametrize("status", [CHALLENGE_NOT_REQUESTED, CHALLENGE_FAILED, CHALLENGE_ASR_FAILED, "expired", "already_used"])
def test_challenge_not_passed_blocks(status):
    r = d(chal=ChallengeInput(status))
    assert r.outcome == COULD_NOT_VERIFY and f"challenge_{status}" in r.blocking


def test_unvalidated_clone_resistance_never_says_authentic_but_can_flag():
    p = profile(clone_resistance_validated=False)
    r = d(prof=p, score=0.99)
    assert r.outcome == COULD_NOT_VERIFY and "clone_detection_unvalidated" in r.blocking
    assert d(prof=p, score=0.99, cons=FLAGGED).outcome == POSSIBLE_AI_VOICE
    assert d(prof=p, score=0.1).outcome == NO_MATCH


def test_speaker_grey_zone_and_mismatch():
    assert d(score=0.7).outcome == COULD_NOT_VERIFY
    r = d(score=0.2)
    assert r.outcome == NO_MATCH and r.confidence == "none"


def test_mismatch_needs_enough_calibration_data():
    r = d(prof=profile(speaker_reject_enabled=False), score=0.1)
    assert r.outcome == COULD_NOT_VERIFY and "voice_does_not_appear_to_match" in r.reasons


def test_poor_and_degraded_audio():
    assert d(quality=q("poor", ["insufficient_speech"]), score=None).outcome == POOR_AUDIO
    r = d(quality=q("degraded", ["noisy"]))
    assert r.outcome == COULD_NOT_VERIFY and "audio_quality_degraded" in r.blocking
    r = d(quality=q("degraded", ["noisy"]), score=0.2)
    assert r.outcome == COULD_NOT_VERIFY and "voice_does_not_appear_to_match" in r.reasons


def test_uncalibrated_channel_cannot_be_authentic():
    r = d(prof=None, cons=SpoofConsensus("uncalibrated"))
    assert r.outcome == COULD_NOT_VERIFY and "channel_uncalibrated" in r.blocking


def test_monotonic_more_evidence_never_upgrades():
    """Starting from the best case, flipping any single signal to a worse state never yields a better outcome."""
    order = [LIKELY_AUTHENTIC, COULD_NOT_VERIFY, NO_MATCH, POSSIBLE_AI_VOICE, POOR_AUDIO]
    best = order.index(d().outcome)
    worse = [
        dict(cons=GREY), dict(cons=MISSING), dict(cons=FLAGGED), dict(replay=UNKNOWN), dict(replay=SUSPECT),
        dict(chal=NOCHAL), dict(chal=ChallengeInput(CHALLENGE_FAILED)), dict(score=0.7), dict(score=None),
        dict(quality=q("degraded", ["noisy"])), dict(prof=profile(clone_resistance_validated=False)),
    ]
    for kw in worse:
        assert order.index(d(**kw).outcome) > best, kw


# --- engine end to end with fake models -----------------------------------------------


@pytest.fixture
def engine():
    return AuthenticationEngine(
        FakeEmbedder(), [FakeDetector(name="aasist"), FakeDetector(name="aasist-l")],
        Calibration.load(CAL_PATH), 8.0, 2.0, replay=FakeReplayDetector(REPLAY_CLEAR, 0.05),
    )


def enroll(engine, f0=140):
    r = engine.enroll(voice_like(f0, 12), 16000)
    assert r.accepted, r.reasons
    return VoiceprintRef(r.wideband, r.narrowband, engine.speaker.name)


def set_spoof(engine, p, names=None):
    for det in engine.detectors:
        if names is None or det.name in names:
            det.fn = lambda w, p=p: p


def test_enroll_produces_wide_and_narrow_references(engine):
    r = engine.enroll(voice_like(140, 12), 16000)
    assert r.accepted and r.wideband is not None and r.narrowband is not None
    assert r.evidence["enrolled_channel"] == "wideband" and r.evidence["spoof_consensus"] == CONSENSUS_CLEARED
    assert len(r.evidence["spoof_detector_results"]) == 2


def test_enroll_rejects_synthetic_noisy_and_unavailable(engine):
    set_spoof(engine, 0.95, ["aasist-l"])  # only the second detector flags: still rejected
    assert engine.enroll(voice_like(140, 12), 16000).reasons == ["synthetic_speech_detected"]
    set_spoof(engine, 0.02)
    assert not engine.enroll(add_noise(voice_like(140, 12), 3), 16000).accepted
    engine.detectors = [UnavailableDetector("missing", name="aasist")]
    assert engine.enroll(voice_like(140, 12), 16000).reasons == ["spoof_check_unavailable"]


def test_verify_evidence_object(engine):
    vp = enroll(engine)
    ev_ = engine.verify(voice_like(140, 4, seed=1), 16000, vp, ChallengeInput(CHALLENGE_PASSED, "c1", 0.9, "orange river", "fake-asr", "t", "h"))
    assert ev_["decision"] == LIKELY_AUTHENTIC and ev_["blocking_reasons"] == []
    for key in ("speaker_similarity", "speaker_profile", "speaker_threshold", "spoof_detector_results", "spoof_consensus",
                "replay_status", "replay_score", "challenge_status", "challenge_match", "audio_quality", "channel_profile",
                "speech_duration", "calibration_version", "decision", "decision_reasons", "blocking_reasons",
                "model_versions", "model_hashes", "timestamp"):
        assert key in ev_, key
    assert ev_["speaker_profile"] == "wideband" and ev_["speaker_threshold"]["accept"] == 0.9
    assert [r["model_name"] for r in ev_["spoof_detector_results"]] == ["aasist", "aasist-l"]
    assert ev_["spoof_detector_results"][0]["threshold"] == {"clear": 0.3, "flag": 0.7}
    assert ev_["model_hashes"]["aasist"] == "fake" and ev_["model_hashes"]["asr:fake-asr"] == "h"
    assert ev_["replay_status"] == REPLAY_CLEAR and ev_["challenge_status"] == CHALLENGE_PASSED


def test_verify_without_challenge_or_replay_is_not_authentic(engine):
    vp = enroll(engine)
    engine.replay_detector = FakeReplayDetector(REPLAY_UNKNOWN)
    ev_ = engine.verify(voice_like(140, 4, seed=1), 16000, vp)
    assert ev_["decision"] == COULD_NOT_VERIFY
    assert {"replay_not_assessed", "challenge_not_requested"} <= set(ev_["blocking_reasons"])


def test_verify_clone_of_enrolled_voice_is_flagged_by_either_detector(engine):
    vp = enroll(engine)
    set_spoof(engine, 0.9, ["aasist-l"])  # identical voice, second detector thinks it's synthetic
    ev_ = engine.verify(voice_like(140, 4, seed=1), 16000, vp, PASSED)
    assert ev_["decision"] == POSSIBLE_AI_VOICE and ev_["speaker_similarity"] >= 0.9
    assert ev_["spoof_consensus"]["flagged_by"] == ["aasist-l"]


def test_verify_detector_disagreement_is_visible(engine):
    vp = enroll(engine)
    set_spoof(engine, 0.5, ["aasist-l"])  # grey zone on one, clear on the other
    ev_ = engine.verify(voice_like(140, 4, seed=1), 16000, vp, PASSED)
    assert ev_["decision"] == COULD_NOT_VERIFY and ev_["spoof_consensus"]["status"] == CONSENSUS_INCONCLUSIVE
    assert ev_["spoof_consensus"]["cleared_by"] == ["aasist"]


def test_verify_crashing_detector_is_recorded_not_fatal(engine):
    vp = enroll(engine)

    def boom(w):
        raise RuntimeError("cuda gone")

    engine.detectors[1].fn = boom
    ev_ = engine.verify(voice_like(140, 4, seed=1), 16000, vp, PASSED)
    assert ev_["decision"] == COULD_NOT_VERIFY
    assert ev_["spoof_detector_results"][1]["status"] == "error" and "cuda gone" in ev_["spoof_detector_results"][1]["failure_reason"]
    assert "spoof_check_unavailable" in ev_["blocking_reasons"]


def test_verify_telephone_clip_uses_narrowband_reference(engine):
    vp = enroll(engine)
    ev_ = engine.verify(telephone(voice_like(140, 4, seed=1)), 16000, vp, PASSED)
    assert ev_["channel_classification"] == "narrowband" and ev_["speaker"]["detail"]["comparison"] == "narrowband"
    assert ev_["decision"] == LIKELY_AUTHENTIC


def test_verify_telephone_clip_against_legacy_voiceprint(engine):
    vp = enroll(engine)
    legacy = VoiceprintRef(vp.wideband, None, vp.model)  # Phase-1 voiceprint: no narrowband reference
    ev_ = engine.verify(telephone(voice_like(140, 4, seed=1)), 16000, legacy, PASSED)
    assert ev_["decision"] == COULD_NOT_VERIFY and "voiceprint_missing_for_channel" in ev_["decision_reasons"]


def test_verify_poor_audio_skips_models(engine):
    vp = enroll(engine)
    calls = []
    set_spoof(engine, 0.0)
    engine.detectors[0].fn = lambda w: calls.append(1) or 0.0
    ev_ = engine.verify(voice_like(140, 1.0), 16000, vp, PASSED)
    assert ev_["decision"] == POOR_AUDIO and "insufficient_speech" in ev_["decision_reasons"]
    assert calls == [] and ev_["spoof_detector_results"][0]["status"] == "skipped"


def test_verify_outdated_model(engine):
    vp = enroll(engine)
    ev_ = engine.verify(voice_like(140, 4, seed=1), 16000, VoiceprintRef(vp.wideband, vp.narrowband, "old-model"), PASSED)
    assert ev_["decision"] == COULD_NOT_VERIFY and "voiceprint_model_outdated" in ev_["decision_reasons"]


def test_verify_resamples_other_rates(engine):
    import librosa

    vp = enroll(engine)
    wav44 = librosa.resample(voice_like(140, 4, seed=1), orig_sr=16000, target_sr=44100)
    assert engine.verify(wav44, 44100, vp, PASSED)["decision"] == LIKELY_AUTHENTIC


def test_calibration_file_shipped_with_app_is_conservative():
    cal = Calibration.load()
    assert cal.status in ("provisional", "validated")
    assert {"wideband", "narrowband"} <= set(cal.profiles)
    assert "targets" in cal.provenance
    assert not any(p.clone_resistance_validated for p in cal.profiles.values()), "likely authentic must stay disabled"


def test_aasist_real_inference_if_weights_present():
    from app.authn.antispoof import AasistDetector
    from app.authn.registry import artifact

    if not artifact("aasist").path.exists():
        pytest.skip("AASIST weights not downloaded (python -m scripts.fetch_models)")
    det = AasistDetector("aasist", threads=2)
    assert det.hash == artifact("aasist").sha256
    r = det.score(np.zeros(16000, dtype=np.float32) + 1e-4 * np.random.default_rng(0).standard_normal(16000).astype(np.float32))
    assert r.available and 0.0 <= r.probability <= 1.0 and r.windows == 1
    long = det.score(np.random.default_rng(1).standard_normal(16000 * 60).astype(np.float32) * 0.01)
    assert long.windows == det.MAX_WINDOWS


# --- corrupted evidence and calibration mismatch --------------------------------------


def test_corrupted_detector_score_is_never_cleared():
    for bad in (float("nan"), float("inf")):
        c = spoof_consensus([ev("a", bad), ev("b", 0.1)], PROFILE)
        assert c.status == CONSENSUS_UNAVAILABLE and "a" in c.missing
    c = spoof_consensus([ev("a", float("nan")), ev("b", 0.95)], PROFILE)
    assert c.status == CONSENSUS_FLAGGED  # the other detector can still flag


def test_calibration_detector_mismatch_fails_closed():
    """Calibration requires 'a' and 'b' but only a detector named 'zzz' is configured."""
    c = spoof_consensus([ev("zzz", 0.01)], PROFILE)
    assert c.status == CONSENSUS_UNAVAILABLE and sorted(c.missing) == ["a", "b"]
    r = d(cons=c)
    assert r.outcome == COULD_NOT_VERIFY and "spoof_check_unavailable" in r.blocking


def test_corrupted_calibration_file_is_rejected(tmp_path):
    import json

    from app.authn.calibration import Calibration

    raw = json.loads(open(CAL_PATH).read())
    del raw["profiles"]["wideband"]["speaker_accept"]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(raw))
    with pytest.raises(TypeError):
        Calibration.load(p)
    p.write_text("{not json")
    with pytest.raises(ValueError):
        Calibration.load(p)


def test_evidence_round_trips_through_json():
    import json

    e = SignalEvidence("spoof", "a", "v", "h", OK, score=0.123456789, threshold={"clear": 0.3, "flag": 0.7}, detail={"windows": 3})
    d_ = json.loads(json.dumps(e.to_dict()))
    assert d_["score"] == 0.1235 and d_["threshold"]["flag"] == 0.7 and d_["detail"]["windows"] == 3
