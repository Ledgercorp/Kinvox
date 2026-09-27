# Replay attacks: what was investigated and what is deployed

**Deployed state: no replay detector. Every check reports `REPLAY_UNKNOWN`, and the
engine never treats UNKNOWN as clear.** The interface (`backend/app/authn/replay.py`) and
the evaluation categories (E replayed genuine, F replayed clone) exist so a detector can be
added and measured without touching the policy.

## The attack

A recording of the real family member (a voicemail, a social video, an earlier call) or of a
clone is played from a device into the call. A replayed genuine recording matches the
voiceprint perfectly and contains no synthesis artefacts, so the speaker verifier and the
spoof detectors both pass it. The consent phrase recorded at enrollment is itself ideal
replay material.

## Candidate signals examined

| Signal | Mechanism | Verdict for Kinvox now |
|---|---|---|
| Acoustic replay artefacts (ASVspoof 2017/2019 PA style detectors) | Loudspeaker and re-recording leave spectral tilt, low-frequency roll-off and reverberation cues learned by a classifier. | The datasets (ASVspoof 2017, 2019 PA) are hosted on Edinburgh DataShare, unreachable from this environment; no trained checkpoint could be obtained. Published cross-device results are weak: models trained on one set of devices and rooms generalise poorly, and a phone line already removes most of the cues. Not deployable without a measured false-alarm rate on genuine phone audio. |
| Speaker-to-microphone transfer characteristics | A second acoustic path (speaker → air → mic) adds a device frequency response on top of the original. | Requires a reference for the "original" channel, which a phone call does not give us. Unmeasured. |
| Room response / reverberation | Replay adds a second room impulse response. | Genuine speakerphone calls also have room reverberation. Without paired recordings the two cannot be separated. |
| Codec behaviour | Double-coded audio (recording codec, then call codec) shows compounded artefacts. | Plausible, but the same happens when a genuine caller is on a VoIP app relayed to a phone. No data. |
| Frequency response, phase characteristics | Loudspeakers band-limit and shift phase. | A phone line band-limits everything to 300–3400 Hz; phase is destroyed by codecs. Only useful on full-band audio, where the recording would most likely be a direct file upload anyway. |
| **Repeated waveform fingerprint** | Compare the clip with recordings Kinvox has seen before (the enrollment recording, previous checks) using a perceptual fingerprint; a near-duplicate is a replay. | The only well-posed signal: near-duplicate detection is easy and measurable. Kinvox does not retain enrollment or check audio, so it would require storing a compact fingerprint of the enrollment phrase. Deferred: it catches exactly one replay source (the enrollment phrase) and needs a stored derivative of biometric data. Recommended for Phase 4 with the privacy model updated. |
| **Challenge timing** | A replayed clip cannot contain a phrase chosen after it was recorded. | Implemented as challenge-response (see `challenge.py`). It is a liveness signal against *static* replay, not a replay detector: the family member asks for the phrase and the app checks the words were said. It does not detect a real-time clone or a human accomplice. |

## Why not a handcrafted threshold

Every acoustic candidate above needs a genuine-vs-replayed distribution on representative
channels to set a threshold with a known false-alarm rate. We have no replayed recordings at
all (categories E and F are empty). A threshold picked without them would produce a signal
whose failure modes are unknown, which is worse than reporting UNKNOWN.

## What the evaluation framework expects

```
eval_data/speakers/<spk>/replay/*         genuine speech of <spk> re-recorded through a loudspeaker + phone/mic
eval_data/speakers/<spk>/replay_clone/*   a clone of <spk> re-recorded the same way
```

At least 100 clips through 3 device/room combinations per category (SECURITY_BAR R7, R8,
R11). Until they exist the harness prints `INSUFFICIENT DATA` for those rows, and
`REPLAY_UNKNOWN` stays a blocker for "likely authentic".

## Phase 4 status

Nothing changed in the decision: `REPLAY_UNKNOWN` still blocks the accept path and never
becomes `REPLAY_CLEAR`. What exists now is the ingestion path, so that recordings can be
added without code changes as soon as they are collected:

- `speakers/<spk>/replay/*` (E, replay of genuine speech) and `speakers/<spk>/replay_clone/*`
  (F) are discovered by `scripts/eval_matching.py`; rows R7, R8 and R11 read from them and
  print `INSUFFICIENT DATA` until ≥ 100 clips through ≥ 3 device/room combinations exist.
- `scripts/eval_matching.py --data <root>` accepts any tree with `PARTITION.json`, so a
  replay collection can be its own root pinned to `final`.
- The corpus manifest records device, room and playback chain per file when provided
  (`MANIFEST.json` `files[*].replay`), which the report uses for the "≥ 3 combinations" count.

Collection protocol (owner action, not something this environment can do): play enrolled
members' genuine clips and their clones through at least three distinct loudspeaker + room +
microphone chains (a phone on speaker across a table, a laptop speaker into a phone, a car
Bluetooth system), record with the app's own recorder, label each file with the chain. Until
then attacks 9 and 10 in `docs/EVALUATION_PHASE4.md` are reported as NOT MEASURABLE.
