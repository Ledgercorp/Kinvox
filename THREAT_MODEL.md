# Kinvox threat model

**Scope.** Kinvox helps a family member decide whether a caller who claims to be a relative
really is that relative. Today's flow: the person being called records or uploads part of the
call, and Kinvox compares it with the claimed relative's enrolled voiceprint. There is also a
shared family PIN. Live call interception is out of scope.

**Assets.** Family members' money and trust. Voiceprints (biometric templates). The family PIN.
Account credentials. Membership of the family group.

**Signals Kinvox has (Phase 3).** (1) Speaker similarity (Resemblyzer GE2E). (2) Two
synthetic-speech detectors (AASIST and AASIST-L, both ASVspoof 2019 LA) combined by a
consensus rule. (3) Audio quality and channel measurements. (4) Challenge-response: a
server-issued one-time phrase, transcribed locally (Whisper tiny.en) and matched. (5) A
replay signal that is always `REPLAY_UNKNOWN` today. (6) The family PIN or passphrase, an
independent channel. (7) Owner approval of every new member before they become a trusted
identity.

**Bottom line.** Kinvox can often tell that a caller is *not* the claimed person. It cannot yet
establish that a caller *is* the claimed person with any measured resistance to AI clones.
The engine reflects this: until clone resistance is validated on realistic clones, a matching
voice produces "could not verify", never "likely authentic". Measured numbers are in
[docs/EVALUATION.md](docs/EVALUATION.md).

Legend: **Detects** = measured on our evaluation data. **May detect** = mechanism in place,
unmeasured or measured on too little data. **Cannot** = no mechanism or known failure.

---

### 1. Random impostor (stranger pretending to be a relative)

- **Detects.** Speaker mismatch on full-band audio. On held-out clean read speech the
  false-accept rate at the speaker threshold was 0.8% (target 1%), and 85% of impostor trials
  ended in "does not match".
- **May detect.** On phone-quality audio the speaker check is much weaker (EER 9.9%), so
  "does not match" is disabled there: impostors get "could not verify" instead.
- **Cannot.** Nothing specific. Error rates on real phone calls and real family voices are
  unmeasured.
- **Mitigations.** Speaker threshold at a target FAR. Grey zone returns "could not verify".
  PIN.
- **Remaining risk.** Low to moderate. Unmeasured on real calls.

### 2. Family acquaintance (knows the family, similar accent/age, maybe similar voice)

- **Detects.** Only what the speaker model separates. Similar voices score higher than random
  impostors.
- **May detect.** Personal knowledge (school names, pets) is not a secret; the PIN is.
- **Cannot.** A sibling or parent with a similar voice may pass the speaker check. Voices
  within one family were not in the evaluation data.
- **Mitigations.** PIN. "Likely authentic" is currently unreachable anyway.
- **Remaining risk.** Moderate for the voice signal. Low if the PIN is used and kept secret.

### 3. Prerecorded genuine speech (replay)

Examples: a voicemail, a social-media video, or a recording of an earlier call played back.

- **Detects.** Nothing acoustically. No replay detector is deployed; every check records
  `REPLAY_UNKNOWN`, which the policy never treats as clear (docs/REPLAY.md).
- **May detect.** Challenge-response: a prerecorded clip cannot contain a phrase the server
  chose seconds ago. Kinvox now transcribes the recording and checks the words itself. A
  static replay therefore fails the challenge. Measured only with synthetic voices (no human
  challenge recordings yet); R10/R11 of the security bar are unmet.
- **Cannot.** A replayed genuine recording will match the voiceprint. The AASIST model was
  trained on logical-access (synthetic) attacks, not replay.
- **Mitigations.** Challenge phrase in the check-a-call screen. PIN. The "likely authentic"
  wording explicitly says a recording can't be ruled out.
- **Remaining risk.** **High** against the voice signal alone. Replay through a phone line is
  hard to detect even with dedicated models (ASVspoof physical-access detectors generalise
  poorly to real devices). Phase 3 option: automatic transcription of the challenge
  response.

### 4. AI voice clone (general)

- **Detects.** Some older clones. See 5 and 6.
- **Cannot.** Establish "real person speaking" with measured confidence.
- **Mitigations.** Synthetic speech overrides a voice match: a clip that matches Bob but scores
  as synthetic is reported as "possible AI-generated voice", never as Bob.
- **Remaining risk.** See 5 and 6.

### 5. Low-quality clone (older or cheaper cloning, audible artefacts)

- **Detects.** On clean audio in our tiny clone set (6 clips from ~2019 YouTube clones of one
  speaker), the detector flagged some clones as synthetic. The speaker model also rated all 6
  as matching the target, which is exactly why speaker similarity alone is not enough.
- **May detect.** Similar-era clones on other channels. The sample is far too small to
  quote a rate.
- **Cannot.** Guarantee detection. With the thresholds tuned for usability on genuine speech,
  half of those old clones would have cleared the spoof check.
- **Mitigations.** Flagging where calibrated. "Likely authentic" disabled until validated.
- **Remaining risk.** Moderate.

### 6. High-quality clone (modern zero-shot TTS/VC from a few seconds of the person's voice)

- **Detects.** Partially, and not enough. Phase 3 generated clones of the evaluation speakers
  with two 2022 open-source systems (YourTTS, FreeVC). Numbers are in docs/EVALUATION.md; in
  short, most clones pass the speaker check and a large share clear both spoof detectors.
  Nothing from 2024+ zero-shot systems or commercial services could be tested.
- **May detect.** Possibly some, if artefacts resemble ASVspoof 2019 attacks. Published work
  suggests detectors trained on ASVspoof 2019 generalise poorly to real-world deepfakes.
- **Cannot.** Be relied on. **This is the core open risk**: a good clone will match the
  voiceprint, and may not be flagged.
- **Mitigations.** Fail-closed policy ("could not verify", never "authentic"). PIN. Hang up
  and call back on a known number. Challenge phrase, which forces real-time generation.
  Real-time voice conversion defeats it, pre-generated clips do not.
- **Remaining risk.** **High.** Phase 3: SSL-based detector, a realistic clone test set,
  recalibration.

### 6b. Real-time clone through the challenge (the hardest case)

The attacker hears the challenge phrase, types or speaks it into a real-time cloning system,
and the clone says it in the victim's voice within a few seconds. YourTTS synthesised a 5.6 s
clone utterance in 1.0 s on this machine's CPU, so the timing is realistic today.

Which signals could catch it:

| Signal | Against a real-time clone |
|---|---|
| Speaker verification | Passes: the clone is built to match. Measured: most YourTTS/FreeVC clones pass (EVALUATION.md). |
| Spoof detectors | The only acoustic signal that can catch it. Measured partial detection with 2022 generators; unknown for current ones. |
| Replay detector | Irrelevant: nothing is replayed. |
| Challenge-response | **Defeated** if the clone speaks the phrase intelligibly. Measured: a share of YourTTS/FreeVC clones passed the ASR check (row Cq in EVALUATION.md). |
| Latency / timing | Plausible signal: a real-time pipeline adds seconds between the request and the response. Not implemented; would need timestamps from the call itself, which a manual clip upload does not have. Listed for the live-call phase. |
| Channel characteristics | Synthesis output is full-band and clean; through a phone line that difference mostly disappears. Bandwidth routing helps only when a "phone" caller arrives suspiciously full-band. Unmeasured. |
| Behavioural signals | Hesitation, odd pauses, refusal to engage in back-and-forth. Only the human on the call can judge these today; the UI tells them to. |
| Family PIN | Holds, unless the PIN itself has leaked. |

Conclusion: challenge-response raises the cost (the attacker needs a real-time system and
must produce the phrase without hesitation) but does not defeat this attack, and Kinvox does
not claim it does. The PIN and calling back on a known number remain the controls that work.

### 7. Stolen enrollment audio / voiceprint

- **Enrollment audio.** Kinvox does not store the recording, only embeddings. But anyone who
  heard or recorded the consent phrase can use it as cloning material. It is ~15 s of clean
  speech, ideal for cloning. Same for public videos of the person.
- **Voiceprint theft (DB compromise).** Embeddings can't be replayed as audio directly, but a
  stolen template lets an attacker tune a clone offline against the same public model until
  it matches.
- **Enrolling someone else's voice (fixed in Phase 3).** A link now only lets someone
  *apply*: the account is a pending member with no rights until the owner approves it by
  typing the applicant's name. Per-person invites record who the link was for and are
  single-use; a name that differs from the invite needs an explicit override. Pending members
  cannot enrol, check, invite or use the PIN. Voiceprints are keyed to the authenticated
  account (nobody can enrol "as" someone else), replacing one needs the account password, and
  every enrollment, approval, rejection and removal is audited.
- **Voiceprints at rest** are AES-256-GCM encrypted with a key outside the database
  (docs/PRIVACY.md).
- **Remaining risk.** Low to moderate. The owner can still approve a stranger if socially
  engineered; there is no identity verification beyond the owner's judgement.

### 8. Compromised family PIN

- **Detects.** Nothing. A correct PIN is a correct PIN.
- **Mitigations.** Stored bcrypt-hashed. Checks rate-limited per user (5 wrong, then 15-min
  lockout) and per IP. The UI tells owners to share the PIN in person, never in text or email.
  The owner can change it. It is independent of the voice models: a model failure can't
  weaken it, and a strong voice match never replaces it.
- **Cannot.** Stop a PIN leaked through a family group chat, social engineering ("what's the
  code again?"), or a family member coerced into sharing it.
- **Remaining risk.** Moderate. Phase 3 ideas: PIN rotation reminders; per-person challenge
  words.

### 9. Noisy, telephone-band or compressed audio

- **Detects.** Channel and quality are measured on every check. Speech too short, heavy
  clipping or very low SNR gives "recording quality too poor". Narrowband (phone) clips are
  compared with a channel-matched narrowband voiceprint and a narrowband threshold profile.
- **May detect.** Compressed audio is routed by measured bandwidth, and noise floors are set
  from measured degradation (docs/EVALUATION.md). There is no explicit codec detector.
- **Measured side effects.** Genuine low-bitrate Opus clips were flagged "possible AI" 4% of
  the time. "Does not match" is suppressed on degraded (noisy) and phone audio.
- **Cannot.** Real phone networks (AGC, packet loss, codec chains) were only simulated.
  Phase 1 voiceprints lack a narrowband reference, so those users must re-enroll before
  phone-quality checks work.
- **Remaining risk.** Moderate. Mainly more "could not verify" for genuine callers, which is
  a usability cost rather than a false sense of security.

### 10. Attacker repeatedly probing the matcher

Attacker goal: tune a clone until Kinvox accepts it. This needs a family account; the
attacker can also run the same open-source models offline without Kinvox at all.

- **Mitigations.** A signed-in user may run 30 checks per hour, and 15 per hour against any
  one family member. Every check is logged with full evidence. Scores in the API response are
  rounded to 4 decimals. The models are public, so rate limits only slow online probing and do
  nothing against offline tuning.
- **Remaining risk.** Moderate to high for a determined attacker. Treat the voice signal as
  evidence, never as a gate on its own.

### 11. Account and API attacks (supporting infrastructure)

- **Password guessing.** Limits of 20 logins per 5 min per IP and 5 per 5 min per email. The
  login does equal bcrypt work whether or not the email exists.
- **Signup enumeration.** Signup still reveals that an email is registered (409).
- **Invite links.** 128-bit random tokens, 7-day expiry, revocable. The public preview is
  rate-limited.
- **Rate limiter state.** In-memory and per process. Run a single API worker, or move it to
  Redis before scaling out.
- **Sessions.** JWTs are not revocable before expiry (7 days). Tokens live in localStorage, so
  an XSS bug would expose them.

---

### 12. Stolen or unlocked trusted device (Phase 4, Path A)

A passkey proves that a registered device answered, not who held it. An attacker with the
member's unlocked phone can confirm a verification request as that member, and a synced passkey
restored onto an attacker-controlled device (through a compromised platform account) can too.
Mitigations: user verification is requested (`preferred`) so a locked device demands biometrics
or PIN; adding a passkey requires the account password; revocation is immediate and audited;
the confirmation text tells the checker what was and was not proven. Not mitigated: an attacker
holding an unlocked device at the moment of the request. See docs/CRYPTOGRAPHIC_IDENTITY.md.

### 13. Social engineering of a device confirmation (Phase 4, Path A)

The scammer, on a separate call with the real member, talks them into tapping "Yes, it's me"
while the victim's request is pending ("your mum will get a pop-up, just accept it"). The
inbox says to confirm only if you are actually talking with the requester right now; requests
expire after five minutes and show who is asking. This remains a human-factors risk; Path C
(call back) is shown alongside for that reason.

### 14. Replay or substitution of a verification request (Phase 4, Path A)

Covered by protocol: every WebAuthn ceremony is single use and expires; a `respond` ceremony's
challenge is derived from the request id and nonce, so an assertion for request A is rejected
for request B (and burns the ceremony); a login assertion cannot answer a request; an expired
request rejects an answer prepared before expiry; the requester cannot answer their own request
and a member of another family cannot see it. Tests: `backend/tests/test_webauthn.py`.

### 6c. Real-time clone against the Strong Check (Phase 4)

The Strong Check adds steps that need understanding (reverse two words, add two numbers) and
exact ordered answers. A live operator relaying through a voice-conversion pipeline can still
answer them; what changes is that a scripted pipeline cannot, and every step is a fresh clip
for the detectors, with response times recorded. It is a liveness signal with more bits, not a
clone detector. Measured in docs/EVALUATION_PHASE4.md (attack 6).

### 15. Phase 5: modern clones against an open, trained countermeasure

Kinvox-CM (docs/KINVOX_CM.md) combines a speaker check with a trained SSL detector. Development
results (docs/EVALUATION_PHASE5.md) change three parts of this model:

- **Retrieval-based voice conversion is fast and cheap.** kNN-VC converts at 0.4x real time
  on two CPU threads and passes the TitaNet speaker check 89 % of the time. A live call through
  a converter is practical without a GPU, and the challenge phrase does not stop it: the
  attacker speaks the phrase and the converter changes the voice.
- **An SSL detector stops most of it, not all.** With the countermeasure in front, 5.3 % of
  kNN-VC clones were still accepted on development speakers, and 4 of 10 speakers were
  defeated at least once. A patient attacker who can retry wins against a per-call 5 % rate.
- **The speaker threshold is not a fixed impostor rate.** A threshold set for 0.5 % impostor
  acceptance on one group of speakers gave about 1 % on another. Score normalisation fixed
  that but let more clones through.

The final evaluation on 30 unseen speakers confirmed it and was worse (docs/EVALUATION_PHASE5.md):
ZipVoice, a zero-shot flow-matching cloner the countermeasure never saw, was accepted by the
complete decision 20.9 % of the time and defeated **27 of 30 speakers** at least once; kNN-VC
clones of new speakers got through 16.9 %; impostor acceptance was 1.5 %. The Kinvox-CM bar
is NOT MET, and voice alone must still never be treated as proof of identity.

None of this replaces Path A: a device-signed confirmation is the only answer a clone cannot
produce.

## What would change these conclusions

1. A consented evaluation set of real family members: phone calls, with clones made by current
   cloning tools, replays through phones and speakers, and within-family impostors.
2. A stronger synthetic-speech detector (SSL-based), measured on (1).
3. Only then: set `clone_resistance_validated` from that measurement. Until then the voice
   path is a "does not match / possibly AI / could not verify" tool plus a PIN.
4. Phase 4 changes what Kinvox *is*: with passkeys registered, a family gets a cryptographic
   "their device confirmed this" answer that no voice clone can produce (docs/TRUST_MODEL.md).
   The voice path stays a signal beside it.
