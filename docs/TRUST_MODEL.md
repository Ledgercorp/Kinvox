# Trust model

Kinvox answers one question for a family: *is the person on this call who they say they are?*
Phase 4 stops treating that as a single probability. There are three ways to get evidence, they
rest on different things, and they are reported separately.

| Path | What it rests on | Best possible outcome | Wording in the app |
|---|---|---|---|
| **A. Trusted device** | A passkey private key on the member's own device signing a challenge bound to this request (`docs/CRYPTOGRAPHIC_IDENTITY.md`) | **CRYPTOGRAPHICALLY CONFIRMED** | "Sam's device confirmed this request" |
| **B. Voice** | Speaker similarity to an enrolled voiceprint, anti-spoofing detectors, channel/quality gates, a spoken challenge phrase, replay assessment (`docs/SECURITY_BAR.md`) | **LIKELY AUTHENTIC** (not enabled: the bar is not met) | today always "Could not verify" for a matching voice, with the reason |
| **C. Human** | Something only the family knows or can do: call back on a known number, the family PIN or passphrase | a decision by the person, not by Kinvox | "Hang up and call back, or ask for the family PIN" |

These are never combined into one score. A page can show a Path A confirmation next to a Path B
"could not verify" and that is the intended reading: the device answered, the voice could not be
judged. Nothing in Path B can raise a result to CONFIRMED and nothing in Path A changes a voice
verdict.

## Definitions

**CRYPTOGRAPHICALLY CONFIRMED** (Path A). All of:

1. The claimed member had, at request time, at least one non-revoked passkey registered while
   signed in and re-authenticated with their password.
2. The requester and the claimed member are active members of the same family and are different
   people.
3. A `respond` ceremony was issued for this request, and its challenge, derived from this
   request's id and nonce, was signed by one of those passkeys, at the configured RP id and
   origin, before the ceremony (120 s) and the request (300 s) expired, with a signature counter
   that did not regress.
4. The ceremony was used exactly once.

What it proves and does not prove is spelled out in `docs/CRYPTOGRAPHIC_IDENTITY.md`. In one
line: the device answered; who held it and whether the request was wise are not proven.

**LIKELY AUTHENTIC** (Path B). Defined by `docs/SECURITY_BAR.md` R1-R14 on a frozen final
evaluation set: speaker similarity above the accept threshold on a calibrated channel, every
required anti-spoof detector clear with at least two lineage-independent detectors agreeing,
clone resistance validated on the current generator families, replay not UNKNOWN, the spoken
challenge passed, audio quality adequate. It is a statistical statement ("on data like our
evaluation set, fewer than X in Y clones/impostors would get here"), never a proof. The outcome
is disabled until the bar is met, and `scripts/check_calibration.py` refuses a calibration that
enables it without a satisfied, frozen bar.

**COULD NOT VERIFY** is the honest default for Path B and is what a perfect real-time clone
currently receives when everything else passes: `clone_detection_unvalidated` and
`replay_not_assessed` block the accept. UNKNOWN never silently becomes CLEAR.

## What each path is vulnerable to

| Attack | A. Device | B. Voice | C. Human |
|---|---|---|---|
| Voice clone, offline TTS | immune | detectors + challenge phrase; unvalidated | immune |
| Real-time voice conversion (says the phrase) | immune | **passes speaker + challenge; blocked only by policy** | immune |
| Replay of a real recording | immune | replay UNKNOWN (blocks accept), challenge phrase | immune |
| Stolen password | can see inbox, cannot sign | can be asked, cannot be answered by voice | can give nothing |
| Stolen unlocked device | **answers as the owner** | immune | may hold the PIN in a chat |
| Social engineering of the member ("tap yes") | **member confirms a request they should not** | needs the member's live voice | PIN leaked in conversation |
| Family PIN guessed / shared | – | – | 6 digits with lockout; passphrases recommended |
| Malicious family owner | can only ask, not answer | can approve a fake member (typed-name confirmation) | – |
| Compromised Kinvox server | could mint sessions, cannot forge signatures without keys, could lie in the UI | could lie | – |

The last row is why the app tells the user what a confirmation proves and why "hang up and call
back" is always shown: none of the three paths is a substitute for that.

## Design rules (kept by code and tests)

1. **No custom cryptography.** WebAuthn through py_webauthn; the only server-side hash derives a
   challenge value that the library then verifies a signature over.
2. **Purposes are separate.** Login ceremonies and call-verification ceremonies are distinct
   kinds; one cannot satisfy the other.
3. **One challenge, one use, one request.** Every ceremony is single use and expires; a respond
   ceremony is bound to its request. Substitution, replay and reuse are tested.
4. **UNKNOWN is never CLEAR.** A missing or failed detector, replay assessment or challenge blocks
   the accept path; the reason is shown.
5. **Voice never unlocks anything.** No account or device recovery by voice match.
6. **Fallback stays independent.** The family PIN is not stored with, derived from or weakened
   by the biometric path.

## What the user sees

`frontend/src/pages/Verify.jsx` shows the three paths in order, strongest first, each labelled
with what it is (proof / signal / human). Path A's states are `REQUESTED`, `DELIVERED`,
`VERIFIED` ("Cryptographically confirmed", green), and `RESPONDED`/`EXPIRED`/`CANCELLED`
("Not confirmed", amber, with the reason). Path B shows the engine's outcome and the primary
reason. Path C is always present.
