# Kinvox

Family voice authentication against AI voice-clone scam calls. Family members enroll a
voiceprint once. When a call claims to be from one of them, you record or upload a clip and
Kinvox compares it to that person's voiceprint. A shared family PIN is the fallback.

This is the MVP: web only, manual verification (no live call interception).

## Layout

```
backend/    FastAPI + SQLAlchemy + Resemblyzer
  app/
    main.py           app, CORS, table creation on boot
    voice.py          embedder interface, Resemblyzer implementation, cosine match
    audio.py          upload decoding
    routers/          auth, families (+PIN), invites, voice (enroll/verify)
  scripts/eval_matching.py   measure speaker separation on your own recordings
  tests/              API tests (use a fake embedder, SQLite or Postgres)
frontend/   React + Vite
  src/audio.js        mic capture and file decoding, converted to 16 kHz mono WAV in the browser
  src/pages/          Signup/Login, Home, Enroll, Verify, Join (invite landing)
```

## Running locally

```bash
docker compose up -d db                  # or any Postgres 16 with a kinvox/kinvox user and db

cd backend
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt      # pulls torch via resemblyzer; a CPU-only torch wheel is enough
cp .env.example .env
uvicorn app.main:app --reload --port 8000

cd ../frontend
npm install
npm run dev                              # http://localhost:5173, proxies /api to :8000
```

Tests: `cd backend && pytest` (SQLite). Against Postgres:
`KINVOX_TEST_DATABASE_URL=postgresql+psycopg://kinvox:kinvox@localhost:5432/kinvox_test pytest`.

Mic recording needs a secure context: `localhost` works, a LAN IP on a phone needs HTTPS.

## How the pipeline works

1. **Enroll** (`POST /api/voiceprints/enroll`). The browser records 10-15 s of the consent phrase
   and converts it to 16 kHz mono WAV. The server trims silence (webrtcvad), requires at least
   8 s of voiced speech, and stores one 256-d Resemblyzer embedding per user. The raw audio is
   not stored. Re-enrolling replaces the voiceprint; `DELETE /api/voiceprints/me` removes it.
2. **Verify** (`POST /api/verify`). Upload a clip plus the claimed family member's id. The server
   embeds it (at least 2 s of speech), takes cosine similarity against the stored voiceprint and
   returns `verified` if `score >= KINVOX_MATCH_THRESHOLD` (default 0.80), otherwise `flagged`.
   Every attempt is written to `verification_logs`, which is the dataset for tuning the threshold.
3. **PIN fallback**. The family owner sets a 4-8 digit PIN (bcrypt-hashed, never shown again).
   The verify screen lets you type what the caller said to check it; 5 wrong tries locks the
   checker out for 15 minutes.
4. **Invites**. `POST /api/invites` returns a 7-day, multi-use link (`/join/<token>`) so it can go
   in a family group chat. On phones the Invite button opens the native share sheet. The link
   opens a page that already names the family and inviter; one tap on Join creates the account,
   joins the family and goes straight to voice enrollment.

## What we know about the matching so far

Measured with `scripts/eval_matching.py`. There was no real human speech available in the build
environment, so these numbers come from 3 synthetic espeak-ng voices. Treat them as a smoke
test of the pipeline, not as accuracy numbers.

| Condition | Same-speaker score | Different-speaker score |
|---|---|---|
| Browser mic, full band | 0.96-0.97 | mean 0.70, max 0.83 |
| Trial clip band-limited to phone quality (8 kHz, 300-3400 Hz), full-band enrollment | 0.57-0.75 | 0.53-0.66 |
| Phone-quality trial against a phone-quality enrollment | 0.97-0.98 | 0.67-0.91 |

Takeaways:

- **Speaker similarity is not clone detection.** Resemblyzer answers "does this sound like the
  same person?" A good voice clone is built to produce exactly that answer. This MVP catches
  low-quality clones and different impostors. It will not reliably catch a high-quality clone of
  the enrolled person. That needs an anti-spoofing model (for example one trained on ASVspoof,
  such as AASIST) that runs alongside the speaker match. This is the biggest open risk. The PIN is
  the control that still works against a perfect clone.
- **Phone audio breaks naive matching.** A browser-enrolled voiceprint compared against
  phone-quality audio lost a lot of same-speaker score. Matching the channel fixed that but
  narrowed the gap to other speakers. Before live-call work, enroll a phone-band embedding as
  well (or enroll over a call), and evaluate on real phone recordings.
- **The 0.80 threshold is a placeholder.** In the synthetic set, two different voices scored
  0.83 against each other. Calibrate on real family recordings
  (LibriSpeech / VoxCeleb for a baseline, then opt-in real users) before trusting the verdict.

Next validation step: run `python -m scripts.eval_matching <dir> [--telephone]` on real
recordings (one folder per speaker, first file = enrollment) plus a set of cloned-voice clips of
the same speakers, and pick the threshold from the resulting false-accept/false-reject rates.

## Not built yet

Live call interception, billing, native apps and B2B are out of scope. Also deferred:
Alembic migrations (tables are created on boot), rate limiting on auth and verify, email
verification, password reset, and invite revocation UI (the `revoked_at` column exists).
