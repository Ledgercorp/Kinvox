"""Read and write voiceprint embeddings through the encryption layer.

Everything that touches Voiceprint.embedding* goes through here, so the
ciphertext never leaks into logs or evidence records by accident.
"""

import numpy as np

from .crypto import get_keyring
from .models import Voiceprint
from .voice import from_bytes, to_bytes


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
    wide = from_bytes(kr.decrypt(vp.embedding, vp.embedding_key_id, _aad(vp, "embedding"))) if vp.embedding else None
    narrow = (
        from_bytes(kr.decrypt(vp.embedding_narrowband, vp.embedding_key_id, _aad(vp, "embedding_narrowband")))
        if vp.embedding_narrowband
        else None
    )
    return wide, narrow
