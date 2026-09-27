# Biometric data: what Kinvox stores and how it is protected

A voiceprint is a biometric identifier. This document is the privacy model; the review
that produced it is summarised at the end.

## What is stored

| Data | Stored? | Where | Protection |
|---|---|---|---|
| Enrollment recording (consent phrase) | **No.** Decoded in memory, embedded, discarded. | – | Never written to disk. Uploads are read into memory (`_read_audio`), not spooled to temp files below the 10 MB cap. |
| Voice embeddings (256-d GE2E, full-band and narrowband) | Yes | `voiceprints.embedding`, `embedding_narrowband` | AES-256-GCM with a key from `KINVOX_EMBEDDING_KEYS` (never in the database). The ciphertext is bound to the user id and column, so a blob moved to another row does not decrypt. Key id stored per row for rotation. Required in production; plaintext with a warning in dev. |
| Verification clip | **No.** | – | Same as enrollment. |
| Verification evidence (scores, thresholds, quality, model hashes, decision) | Yes | `verification_logs.evidence` (JSON) | Contains no audio and no embeddings (tested). Scores are rounded. |
| Challenge phrase, transcript, match score | Yes | `challenges` | The phrase is public once spoken; the transcript is ≤ 500 chars of what the ASR heard. No audio. |
| Family PIN | Hash only | `families.pin_hash` | bcrypt, cost 12. Never logged; audit rows record only match/mismatch and lockout state (tested). |
| Passwords | Hash only | `users.password_hash` | bcrypt, cost 12. |
| Audit trail | Yes | `audit_events` | Actor, subject, event, small detail dict; the helper asserts that keys named pin/password/embedding/audio/token/secret never appear. |

## Lifecycle

- **Enrollment** requires an active (owner-approved) membership, explicit consent, and the
  account password when replacing an existing voiceprint. Every enrollment and re-enrollment
  is audited with the voiceprint version.
- **Deletion** (`DELETE /api/voiceprints/me`) removes the row. Removing or rejecting a member
  deletes their voiceprint too. Deletion is audited. There is no soft delete.
- **Backups and exports.** Database dumps contain ciphertext, not embeddings, as long as the
  key is set. A dump plus the key file is equivalent to the live data; keep them apart.
  `pg_dump` of a dev database (no key) contains plaintext embeddings.
- **Plaintext rows from before encryption** (Phase 1 voiceprints, or dev rows written with no
  key) are encrypted at startup whenever a key is configured
  (`app.voiceprints.encrypt_legacy_voiceprints`). This covers only rows with no key id, is
  all-or-nothing and changes nothing on a second run. A malformed plaintext row stops startup,
  naming the voiceprint ids (never their bytes); delete those rows so the members re-enroll.
  With a key configured, a plaintext row is never used for matching (verify fails closed).
- **Key rotation.** `KINVOX_EMBEDDING_KEYS="k2:...,k1:..."` then
  `python -m scripts.rotate_embedding_key` re-encrypts every row under `k2`; drop `k1`
  afterwards. Rows still under a removed key fail closed (503 on verify) rather than being
  compared as garbage.
- **Model changes.** Embeddings are only comparable within one speaker model; the model
  name is stored with the row and a mismatch yields "could not verify" until re-enrollment.

## Logging

Application logs use the standard `logging` module at INFO. Embedding bytes and audio never
pass through a log call; evidence dictionaries are built from scalars. The test suite checks
that no verification response, log row or audit row contains an embedding-sized array or the
word "embedding" as data.

## What an attacker with the database gets

- With the key: the embeddings. They cannot be turned back into audio directly, but they let
  an attacker tune a clone offline against the same public model. Treat a key leak as a
  breach requiring re-enrollment.
- Without the key: ciphertext, bcrypt hashes, names, emails, the audit trail and evidence
  (which reveals check outcomes and timestamps, not voices).

## Phase 4: passkeys and verification requests

- `webauthn_credentials` stores the credential id, the **public** key (COSE), the signature
  counter, AAGUID, transports, backup flags, a nickname and timestamps. The private key never
  leaves the member's device. Revoked credentials are kept with `revoked_at` for the audit
  trail; nothing in them is biometric (platform biometrics stay on the device).
- `webauthn_ceremonies` holds random challenges for at most 120 s and is single use.
- `verification_requests` holds who asked whom, timestamps, a nonce and a `result` document
  (credential id, nickname, flags, counter, RP id, time, the challenge and nonce in base64url).
  The API strips the challenge and nonce from responses. No audio is involved in Path A.
- `challenge_sessions` (Strong Check) stores the generated steps, transcripts, match scores,
  timings and the engine outcome per step. Audio is never stored; transcripts are of the
  challenge answer only.
- New audit events: `passkey_registered`, `passkey_revoked`, `passkey_login`,
  `passkey_register_failed`, `vr_created`, `vr_verified`, `vr_response_rejected`,
  `vr_cancelled`, with actor, subject, family and client IP as before.
- Challenger speaker models (CAM++, TitaNet) produce vectors stored through the same
  AES-256-GCM path; the voiceprint records the model name, and a model change forces
  re-enrolment rather than comparing across embedding spaces.

## Review findings (Phase 3)

1. Raw recordings were already not retained; confirmed there is no temp-file path.
2. Embeddings were stored in plaintext: fixed with application-level AES-GCM. Pre-existing
   plaintext rows were left plaintext until someone ran the rotation script; they are now
   encrypted automatically at startup (see Lifecycle).
3. Evidence records could not contain embeddings by construction; a test now enforces it.
4. Removing a member already deleted their voiceprint; rejection now does too.
5. No backup policy existed; documented above. Still open: a documented key-management
   procedure for the deployment (HSM/KMS) and a retention period for audit and evidence rows.
