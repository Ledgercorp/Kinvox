"""Read and write voiceprint embeddings through the encryption layer.

Everything that touches Voiceprint.embedding* goes through here, so the
ciphertext never leaks into logs or evidence records by accident.
"""

import logging

import numpy as np
from sqlalchemy.orm import Session

from .crypto import MAGIC, get_keyring
from .models import Voiceprint
from .voice import from_bytes, to_bytes

log = logging.getLogger("kinvox.voiceprints")


class LegacyVoiceprintError(RuntimeError):
    """Plaintext voiceprints that cannot be encrypted because their bytes are not a valid embedding."""


def _aad(vp: Voiceprint, field: str) -> bytes:
    # Binds the ciphertext to its row and column: a blob copied to another user's row won't decrypt.
    return f"{vp.user_id}:{field}".encode()


def store(vp: Voiceprint, wideband: np.ndarray | None, narrowband: np.ndarray | None) -> None:
    kr = get_keyring()
    vp.embedding, kid = kr.encrypt(to_bytes(wideband), _aad(vp, "embedding")) if wideband is not None else (None, kr.current)
    if narrowband is not None:
        vp.embedding_narrowband, kid = kr.encrypt(to_bytes(narrowband), _aad(vp, "embedding_narrowband"))
    else:
        vp.embedding_narrowband = None
    vp.embedding_key_id = kid if kr.enabled else None


def load(vp: Voiceprint) -> tuple[np.ndarray | None, np.ndarray | None]:
    kr = get_keyring()
    if kr.enabled and vp.embedding_key_id is None and (vp.embedding or vp.embedding_narrowband):
        # Encryption is on but this row was never encrypted: refuse to use biometric data kept in plaintext.
        raise ValueError("voiceprint is stored unencrypted; restart the API to encrypt legacy voiceprints")
    wide = from_bytes(kr.decrypt(vp.embedding, vp.embedding_key_id, _aad(vp, "embedding"))) if vp.embedding else None
    narrow = (
        from_bytes(kr.decrypt(vp.embedding_narrowband, vp.embedding_key_id, _aad(vp, "embedding_narrowband")))
        if vp.embedding_narrowband
        else None
    )
    return wide, narrow


def _legacy_vector(blob: bytes | None) -> np.ndarray | None:
    if blob is None:
        return None
    if not blob or len(blob) % 4 or blob.startswith(MAGIC):
        raise ValueError("not a float32 embedding")
    vec = from_bytes(blob)
    if not np.all(np.isfinite(vec)) or not np.any(vec):
        raise ValueError("not a usable embedding")
    return vec


def encrypt_legacy_voiceprints(db: Session) -> int:
    """Encrypt every voiceprint stored in plaintext (Phase 1 rows, rows written before a key was set).

    Only rows without a key id are touched, so already-encrypted rows are never re-encrypted and a
    second run changes nothing. All-or-nothing: if any legacy row is malformed, nothing is written and
    LegacyVoiceprintError names the voiceprint ids (never their bytes). Returns the number encrypted.
    """
    kr = get_keyring()
    if not kr.enabled:
        raise RuntimeError("KINVOX_EMBEDDING_KEYS is not set; legacy voiceprints cannot be encrypted")
    rows = db.query(Voiceprint).filter(Voiceprint.embedding_key_id.is_(None)).all()
    malformed = []
    for vp in rows:
        try:
            wide, narrow = _legacy_vector(vp.embedding), _legacy_vector(vp.embedding_narrowband)
        except ValueError:
            malformed.append(str(vp.id))
            continue
        store(vp, wide, narrow)
    if malformed:
        db.rollback()
        raise LegacyVoiceprintError(
            f"{len(malformed)} plaintext voiceprint(s) are malformed and were not encrypted: {', '.join(malformed)}. "
            "Delete them (those members must re-enroll); no voiceprints were changed."
        )
    db.commit()
    if rows:
        log.info("encrypted %d legacy plaintext voiceprint(s) under key %r", len(rows), kr.current)
    return len(rows)
