# Phase 5 archive (historical evidence, frozen)

Phase 5 is complete and is never re-tuned, re-scored as a final, or edited in place. Its final
set is **development information** from Phase 6 on: it may be analysed diagnostically, never used
as a final evaluation again.

| Item | Value |
|---|---|
| Branch | `claude/kinvox-voice-auth-mvp-tem2f5` (no further pushes from Phase 6) |
| Head at completion | `96ad87f46c0e36aaea3a14cc325d47558b003136` |
| Tag | `phase5-final` (created locally; the session's git proxy refuses tag pushes with HTTP 403, so the branch head above is the remote archive point) |
| Freeze commit | `eb8028a` (FROZEN.json, policy fingerprint `3b63460954fda203c53ab1e2e30db89cbd888813d132d415dfbcab987c0f63f9`) |
| Champion bundle | `b443d1b5652a`, `backend/kinvox_ml/champion/bundle.json` sha256 `d15694b2960f183a5fa035717237495bbe2ca0fbccce6b7b05c534f5b363e7e5` |
| FROZEN.json sha256 | `3880af41e145d64b3d97598ef42e22e2da6647c214e6acfd6cf617315510c502` |
| Final result `docs/eval/phase5/final.json` sha256 | `991ddcf0d5ea434bf682655b6f99bea8d2f4bb13fda642dad63c365b7c081f0f` |
| Final corpus (1,200 files) | `docs/eval/phase5/final_corpus_manifest.json`, corpus sha256 `583185bbeca89968757944ca3e8ec6e6ffeeb4efbedebde017b3439a5e9e15ab` |
| Final bank index sha256 | `f483b1bf056ae090be9f9ca92cfbef33e18e9335c8e001dcad504d004aeb494f` |
| Development manifest | `p5_data/manifest_v1.jsonl`, hash `6400310b33a11f345ff35fbd02082574e66559a05de84baf467c2bead3b42489` (5,121 clips) |
| Speaker partition | `backend/kinvox_ml/partitions/speakers_v1.json` sha256 `a385edacce8061b052359a5428ea483ccff41228edc3696b545201838c6b2f6a` |

Result: Kinvox-CM security bar **NOT MET** (docs/EVALUATION_PHASE5.md).

## How Phase 6 keeps it intact

- Phase 6 code lives in new modules (`backend/kinvox_ml/p6/`). None of the files covered by the
  Phase 5 policy fingerprint (`policy.py`, `fusion/fuse.py`, `registry.py`, `partition.py`,
  `augment.py`, `artifacts.json`, `partitions/speakers_v1.json`, `champion/bundle.json`) is edited;
  a test recomputes the fingerprint and compares it with FROZEN.json.
- The files above and the Phase 5 documents are hash-checked by `tests/test_phase5_archive.py`.
- Phase 6 has its own champion registry, bar, partitions and freeze record.
