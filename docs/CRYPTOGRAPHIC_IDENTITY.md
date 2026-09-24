# Cryptographic identity: passkeys and trusted-device confirmation

Phase 4 adds a verification path that does not depend on how a voice sounds. A family member
registers a **passkey** (WebAuthn credential) on their own phone or computer. When someone
receives a suspicious call, they ask Kinvox to send a **verification request** to that member's
registered devices. Only a device holding the private key can answer, and the answer is a
signature over a one-time challenge that is bound to that specific request.

This is Path A in `docs/TRUST_MODEL.md`. Its outcome is either **CRYPTOGRAPHICALLY CONFIRMED**
or nothing. It is never mixed into the voice score.

## What is used, and what is not

| Concern | Choice |
|---|---|
| Protocol | W3C WebAuthn Level 2 / FIDO2 (`navigator.credentials.create` / `get`) |
| Server library | `py_webauthn` 3.0.0 (Duo Labs / Cisco, BSD-3), `webauthn==3.0.0` in `backend/requirements.txt` |
| Browser side | `frontend/src/webauthn.js`: only base64url <-> ArrayBuffer conversion around the browser API |
| Algorithms | Whatever py_webauthn offers by default (ES256 first); the tests use ES256 |
| Attestation | `none`. Kinvox does not verify device make or model, and no attestation root store is shipped |
| Custom cryptography | **None.** Kinvox never signs, verifies, hashes keys or parses CBOR itself. The one hash it computes (below) derives a challenge value; the signature over it is verified by the library |
| Relying-party id | `KINVOX_WEBAUTHN_RP_ID` (default `localhost`), origins `KINVOX_WEBAUTHN_ORIGINS` (default `http://localhost:5173`) |

Passkeys are only as trustworthy as the relying-party id. A deployment must set the RP id to
the real domain and the origins to the real URL(s); the defaults exist for development only.

## Data model

`backend/app/models.py`, migration `0006_webauthn`:

- `webauthn_credentials`: credential id (unique), COSE public key, signature counter, AAGUID,
  transports, backup-eligible / backup-state flags, nickname, `created_at`, `last_used_at`,
  `revoked_at`. **Only the public key is stored.** The private key never leaves the device.
- `webauthn_ceremonies`: one row per `options` call. `kind` is `register`, `login` or
  `respond`; each carries its own random 32-byte challenge, expires after
  `KINVOX_WEBAUTHN_CEREMONY_TTL_SECONDS` (120) and is **single use** (`used_at` is set before the
  response is even parsed, so a failed response also burns the challenge).
- `verification_requests`: requester, claimed member, `nonce` (32 random bytes), `status`,
  `expires_at` (`KINVOX_VERIFICATION_REQUEST_TTL_SECONDS`, 300), `delivered_at`, `responded_at`,
  the responding credential and a `result` document.

## Purposes are separate

A signature is only meaningful for the purpose whose challenge it signs. Kinvox has two:

1. **Login** (`/api/webauthn/login/*`): proves control of the account's passkey to obtain a
   session token. It says nothing about any call.
2. **Call verification** (`/api/verification-requests/*`): proves that a registered device of the
   claimed member answered *this* request. The challenge for a `respond` ceremony is

   ```
   sha256("kinvox-vr:" || request_id || request_nonce || random_32_bytes)
   ```

   so an assertion made for request A cannot be presented for request B, and the signed value
   commits to the request's nonce. A `login` ceremony cannot be used to answer a request, nor a
   `respond` ceremony to log in (`kind` is checked when the ceremony is consumed).

Kinvox never derives a call verdict from a login, and never lets a verification response create
a session.

## Verification-request state machine

```
REQUESTED --(claimed member's client fetches inbox or respond options)--> DELIVERED
REQUESTED | DELIVERED --(valid assertion)--> VERIFIED
REQUESTED | DELIVERED --(assertion presented but invalid)--> RESPONDED   (terminal, not confirmed)
REQUESTED | DELIVERED --(TTL passes)--> EXPIRED
REQUESTED | DELIVERED --(requester cancels)--> CANCELLED
```

Only `VERIFIED` means anything. `RESPONDED` records that a device *tried* and failed
(wrong origin, revoked passkey, counter regression, bad signature...). The request is closed at
that point rather than left open for retries, so a failure is visible to the requester as
"Not confirmed" and is audited (`vr_response_rejected`).

Who may do what:

| Action | Allowed for |
|---|---|
| create | an active member, for another active member of the same family who has at least one non-revoked passkey. Never for yourself |
| inbox / respond | the claimed member only. The requester cannot answer their own request; a third member cannot see it |
| poll / cancel | the requester only |

## What "cryptographically confirmed" proves, and what it does not

It proves that, within the request's lifetime, a device holding the private key of a passkey
registered to that member's Kinvox account (at a time when they were signed in and typed their
password) signed the challenge for this request, at the configured origin.

It does **not** prove:

- **Who is holding the device.** A stolen, unlocked phone answers just like its owner. User
  verification (`userVerification: "preferred"`) is requested but not required, because many
  security keys cannot do it; the UI tells the requester this explicitly.
- **That the request was legitimate.** A social engineer on another call could talk the victim
  into tapping "Yes, it's me". The inbox text says to confirm only if you are actually talking to
  the requester right now.
- **Anything about the audio.** The confirmation and the voice check are shown as separate paths
  and are never combined into one probability.

An adversary with the victim's **password but not their device** can log in, see the inbox, and
press the button, but the browser has no credential to sign with. Nothing is sent. The request
stays `DELIVERED` and expires (exercised in `frontend/e2e/passkey.cjs`).

## Signature counters and multi-device (synced) passkeys

Authenticators that keep a counter must report a strictly increasing value. py_webauthn rejects
an assertion whose counter is not greater than the stored one; the stored value is updated on
every successful assertion. A cloned authenticator (extracted keys) that reuses an old counter
is therefore rejected (`test_cloned_authenticator_counter_regression`).

Synced passkeys (iCloud Keychain, Google Password Manager, ...) report counter `0` and set the
backup-eligible / backup-state flags. They are accepted, and the flags are stored and shown in the
credential list ("synced passkey"). Kinvox does not currently refuse them or treat them as weaker;
if a deployment wants hardware-bound keys only, the flags are already recorded, so the policy can
be added without a schema change. The confirmation `result` records `backup_eligible`,
`backup_state` and the counter observed.

## Registration, revocation, recovery

- **Registration** needs a signed-in session *and* the account password again
  (`/api/webauthn/register/verify`), so a stolen session cookie alone cannot add a trusted device.
  It is audited (`passkey_registered`).
- **Multiple devices** per account are supported; each is listed with its nickname, creation
  and last-use time.
- **Revocation** also needs the password, is immediate (a revoked credential fails both login and
  verification requests) and is audited (`passkey_revoked`). Rows are kept (`revoked_at`), not
  deleted, so a confirmation made before revocation still points at the credential that made it.
- **Recovery.** Passkeys are an addition to the password, not a replacement. Losing every device
  means falling back to password login and registering a new passkey. There is no self-service
  reset of the password by passkey and no account recovery by voice: an account whose password
  and devices are both gone needs the family owner to remove and re-invite the member. Kinvox
  deliberately does not let a voice match unlock anything cryptographic.

## Interaction with the family and the audit log

Every request and response is an `audit_events` row (`vr_created`, `vr_verified`,
`vr_response_rejected`, `vr_cancelled`) with the family, actor and subject, so a family owner
can later see who asked whom, when, and what answered. Removing a member from the family does
not revoke their passkeys on the credential rows, but a request can only target *active*
members, so a removed member can no longer be asked or answer.

## Tests

`backend/tests/softauthn.py` is a software authenticator written from the specification
(ES256, attestation `none`, real authenticator-data flags and counters). It is used only by the
tests, so the tests exercise py_webauthn's verification rather than its own encoder.
`backend/tests/test_webauthn.py` covers registration (password, expired, reused and
cross-account ceremonies, wrong RP id, wrong origin, challenge mismatch), login (replay, reuse,
expiry, forged challenge, cloned-counter regression, synced passkeys, another user's credential),
multiple devices and removal, and verification requests (lifecycle, delivery, replay,
substitution across requests, wrong origin, revoked device, expiration before and after an
assertion was prepared, cancellation, cross-family, self-approval, unauthorized responder,
pending members, second device of the right user).

`frontend/e2e/passkey.cjs` runs the same flow in Chromium against a **virtual authenticator**
(CDP WebAuthn domain). It demonstrates the protocol and the UI; it does not demonstrate any
specific phone or operating system.

## Known limitations

- `localhost` defaults; no production RP id or origin has been exercised.
- No attestation: Kinvox cannot tell a hardware key from a software one. It records AAGUIDs
  but does not interpret them.
- User verification is preferred, not required.
- Push delivery does not exist. "Delivery" means the claimed member's client polled the inbox
  (every 4 s while the home screen is open). A member who is not looking at Kinvox will not know
  a request is waiting; the request simply expires.
- Requests live 5 minutes and are polled by the requester every 2 s; there is no WebSocket.
