"""Application-level encryption for voice embeddings (biometric templates).

AES-256-GCM via `cryptography`. Keys live outside the database, in
KINVOX_EMBEDDING_KEYS="<id>:<base64 32 bytes>,<id>:<base64 32 bytes>"; the first
entry is the current key, later ones are kept for reading and for rotation
(scripts/rotate_embedding_key.py). A row records which key encrypted it.

Without a configured key the app stores plaintext and logs a warning in dev;
in production it refuses to start (see config.get_settings).
"""

import base64
import logging
import os
import secrets
from dataclasses import dataclass

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

log = logging.getLogger("kinvox.crypto")

MAGIC = b"KVX1"  # ciphertext prefix so plaintext rows from before encryption can be told apart


@dataclass(frozen=True)
class Keyring:
    keys: dict[str, bytes]  # id -> 32-byte key
    current: str | None

    @classmethod
    def from_env(cls, value: str | None) -> "Keyring":
        if not value:
            return cls({}, None)
        keys: dict[str, bytes] = {}
        current = None
        for part in value.split(","):
            kid, _, b64 = part.strip().partition(":")
            raw = base64.b64decode(b64)
            if len(raw) != 32 or not kid:
                raise ValueError("KINVOX_EMBEDDING_KEYS entries must be '<id>:<base64 of 32 bytes>'")
            keys[kid] = raw
            current = current or kid
        return cls(keys, current)

    @property
    def enabled(self) -> bool:
        return self.current is not None

    def encrypt(self, plaintext: bytes, aad: bytes) -> tuple[bytes, str | None]:
        """Return (blob, key_id). With no key configured the blob is the plaintext and key_id None."""
        if not self.enabled:
            return plaintext, None
        nonce = secrets.token_bytes(12)
        ct = AESGCM(self.keys[self.current]).encrypt(nonce, plaintext, aad)
        return MAGIC + nonce + ct, self.current

    def decrypt(self, blob: bytes, key_id: str | None, aad: bytes) -> bytes:
        if key_id is None:
            if blob.startswith(MAGIC):
                raise ValueError("ciphertext stored without a key id")
            return blob  # legacy plaintext row
        if key_id not in self.keys:
            raise KeyError(f"embedding key {key_id!r} is not configured; cannot decrypt")
        if not blob.startswith(MAGIC):
            raise ValueError("row claims a key id but is not ciphertext")
        nonce, ct = blob[4:16], blob[16:]
        return AESGCM(self.keys[key_id]).decrypt(nonce, ct, aad)


_keyring: Keyring | None = None


def get_keyring() -> Keyring:
    global _keyring
    if _keyring is None:
        _keyring = Keyring.from_env(os.environ.get("KINVOX_EMBEDDING_KEYS"))
        if not _keyring.enabled:
            log.warning("KINVOX_EMBEDDING_KEYS not set: voice embeddings are stored unencrypted")
    return _keyring


def set_keyring(k: Keyring | None) -> None:
    global _keyring
    _keyring = k


def new_key_env_entry(kid: str) -> str:
    return f"{kid}:{base64.b64encode(secrets.token_bytes(32)).decode()}"
