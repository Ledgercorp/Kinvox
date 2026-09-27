"""Re-encrypt every voiceprint with the current KINVOX_EMBEDDING_KEYS entry.

    KINVOX_EMBEDDING_KEYS="k2:<new>,k1:<old>" python -m scripts.rotate_embedding_key

Rows encrypted with an older key (or stored plaintext before encryption was
enabled) are decrypted with the key they name and written back under the
current key. Afterwards the old key can be removed from the environment.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.crypto import get_keyring  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.models import Voiceprint  # noqa: E402
from app.voiceprints import encrypt_legacy_voiceprints, load, store  # noqa: E402


def main() -> None:
    kr = get_keyring()
    if not kr.enabled:
        sys.exit("KINVOX_EMBEDDING_KEYS is not set")
    done = skipped = 0
    with SessionLocal() as db:
        encrypt_legacy_voiceprints(db)  # plaintext rows first; they then count as current
        for vp in db.query(Voiceprint).all():
            if vp.embedding_key_id == kr.current:
                skipped += 1
                continue
            wide, narrow = load(vp)
            store(vp, wide, narrow)
            done += 1
        db.commit()
    print(f"re-encrypted {done} voiceprints under key {kr.current!r}; {skipped} already current")


if __name__ == "__main__":
    main()
