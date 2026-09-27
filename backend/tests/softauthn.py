"""A software WebAuthn authenticator for tests.

It produces the same JSON a browser hands back from navigator.credentials.create()/get():
attestation format "none", ES256 (COSE alg -7) keys, a 32-bit signature counter and the
usual authenticator-data flags. It is deliberately *not* a py_webauthn helper: the
responses are built from the spec so the tests exercise the library's verification,
not its own encoder. Nothing here is used by the application.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass, field

import cbor2
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

FLAG_UP, FLAG_UV, FLAG_BE, FLAG_BS, FLAG_AT = 0x01, 0x04, 0x08, 0x10, 0x40


def b64url(b: bytes) -> str:
    import base64

    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def b64url_decode(s: str) -> bytes:
    import base64

    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


@dataclass
class SoftCredential:
    rp_id: str
    credential_id: bytes
    key: ec.EllipticCurvePrivateKey
    sign_count: int = 0
    aaguid: bytes = b"\x00" * 16
    user_handle: bytes | None = None
    backup_eligible: bool = False
    backup_state: bool = False

    def cose_public_key(self) -> bytes:
        nums = self.key.public_key().public_numbers()
        return cbor2.dumps({1: 2, 3: -7, -1: 1, -2: nums.x.to_bytes(32, "big"), -3: nums.y.to_bytes(32, "big")})


@dataclass
class SoftAuthenticator:
    """One device. `origin` is what the browser would report in clientDataJSON."""

    origin: str = "http://localhost:5173"
    user_verified: bool = True
    backup_eligible: bool = False
    backup_state: bool = False
    counter_enabled: bool = True
    credentials: dict[bytes, SoftCredential] = field(default_factory=dict)

    # -- helpers --------------------------------------------------------------------------

    def _client_data(self, typ: str, challenge: bytes, origin: str | None = None) -> bytes:
        return json.dumps(
            {"type": typ, "challenge": b64url(challenge), "origin": origin or self.origin, "crossOrigin": False}
        ).encode()

    def _flags(self, extra: int = 0) -> int:
        f = FLAG_UP | extra
        if self.user_verified:
            f |= FLAG_UV
        if self.backup_eligible:
            f |= FLAG_BE
        if self.backup_state:
            f |= FLAG_BS
        return f

    # -- ceremonies -----------------------------------------------------------------------

    def create(self, options: dict, *, rp_id: str | None = None, origin: str | None = None) -> dict:
        """Answer PublicKeyCredentialCreationOptions (as returned by options_to_json)."""
        rp_id = rp_id or options["rp"]["id"]
        challenge = b64url_decode(options["challenge"])
        assert any(p["alg"] == -7 for p in options["pubKeyCredParams"]), "server must accept ES256"
        cred = SoftCredential(
            rp_id=rp_id, credential_id=os.urandom(32), key=ec.generate_private_key(ec.SECP256R1()),
            user_handle=b64url_decode(options["user"]["id"]),
            backup_eligible=self.backup_eligible, backup_state=self.backup_state,
        )
        self.credentials[cred.credential_id] = cred
        auth_data = (
            hashlib.sha256(rp_id.encode()).digest()
            + bytes([self._flags(FLAG_AT)])
            + struct.pack(">I", cred.sign_count)
            + cred.aaguid
            + struct.pack(">H", len(cred.credential_id))
            + cred.credential_id
            + cred.cose_public_key()
        )
        att_obj = cbor2.dumps({"fmt": "none", "attStmt": {}, "authData": auth_data})
        client_data = self._client_data("webauthn.create", challenge, origin)
        return {
            "id": b64url(cred.credential_id), "rawId": b64url(cred.credential_id), "type": "public-key",
            "authenticatorAttachment": "platform", "clientExtensionResults": {},
            "response": {
                "clientDataJSON": b64url(client_data), "attestationObject": b64url(att_obj),
                "transports": ["internal"],
            },
        }

    def get(self, options: dict, *, credential_id: bytes | None = None, rp_id: str | None = None,
            origin: str | None = None, challenge: bytes | None = None, bump_counter: bool = True) -> dict:
        """Answer PublicKeyCredentialRequestOptions. Overrides let tests forge wrong values."""
        rp_id = rp_id or options["rpId"]
        challenge = challenge if challenge is not None else b64url_decode(options["challenge"])
        if credential_id is None:
            allowed = [b64url_decode(d["id"]) for d in options.get("allowCredentials", [])]
            usable = [c for c in allowed if c in self.credentials] or list(self.credentials)
            assert usable, "no credential on this authenticator matches allowCredentials"
            credential_id = usable[0]
        cred = self.credentials[credential_id]
        if self.counter_enabled and bump_counter:
            cred.sign_count += 1
        auth_data = hashlib.sha256(rp_id.encode()).digest() + bytes([self._flags()]) + struct.pack(">I", cred.sign_count if self.counter_enabled else 0)
        client_data = self._client_data("webauthn.get", challenge, origin)
        sig = cred.key.sign(auth_data + hashlib.sha256(client_data).digest(), ec.ECDSA(hashes.SHA256()))
        return {
            "id": b64url(cred.credential_id), "rawId": b64url(cred.credential_id), "type": "public-key",
            "authenticatorAttachment": "platform", "clientExtensionResults": {},
            "response": {
                "clientDataJSON": b64url(client_data), "authenticatorData": b64url(auth_data),
                "signature": b64url(sig), "userHandle": b64url(cred.user_handle) if cred.user_handle else None,
            },
        }

    def clone(self) -> "SoftAuthenticator":
        """A copy of this device with the same private keys (an extracted/cloned authenticator)."""
        import copy

        other = SoftAuthenticator(origin=self.origin, user_verified=self.user_verified, counter_enabled=self.counter_enabled)
        other.credentials = {k: copy.copy(v) for k, v in self.credentials.items()}
        return other
