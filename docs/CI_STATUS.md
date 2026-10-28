# CI status: GREEN as of 2026-10-28 (history of the block kept below)

GitHub-hosted runners execute `.github/workflows/ci.yml`, and run 113 (head `1309f08`) is the
first fully passing CI run in this project's history: both jobs green, every backend step run,
4m10s end to end.

| Step (backend job, run 40751854673) | Result |
|---|---|
| ffmpeg install, CPU-only torch install, model registry integrity | success |
| Tests (SQLite, fake models) | success, 79 s |
| Tests (Postgres 16) | success, 66 s |
| Migrations from empty + `alembic check` + downgrade/upgrade | success |
| Calibration file well-formed and policy conservative | success |
| `frontend` job (`npm ci`, `npm run build`) | success, 27 s |

## How it got there

Runners started working on 2026-10-01. The `frontend` job passed immediately; the `backend` job
reached the test suite and failed there on a missing system binary, not on the account-level block
this page was written about:

| Observation (run 37146127802, head `847b23bb`, 2026-10-03) | Value |
|---|---|
| `frontend` | success in 12 s, all five steps ran |
| `backend` | failure at step 7 of 10, "Tests (SQLite, fake models)", after 88 s of tests |
| Result | `4 failed, 181 passed, 6 skipped, 3 errors` |
| Every failure and error | `FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'` |
| Steps skipped as a consequence | Postgres tests, migrations, the calibration guard |

`kinvox_ml/augment.py` shells out to `ffmpeg` for the codec conditions (cellular, Opus, MP3, AAC),
and the `ubuntu-latest` image no longer ships it. Fixing that took two pushes: the first
(`1b0bd80`) added the install step but gave it a name containing `": "`, which is illegal in an
unquoted YAML scalar, so GitHub could not parse the workflow and run 112 failed in 0 s with no
jobs — the same signature as the old block, from an entirely different cause. `1309f08` fixed the
name and the file parses. Reproduced locally by calling
`augment.apply_named` for those four ops with `ffmpeg` removed from `PATH` (identical
`FileNotFoundError`) and with it present (all four reproducible, finite, length-preserving — what
the tests assert). Fixed by installing `ffmpeg` in the backend job.

Cosmetic, not fixed here: the Postgres service health check is `pg_isready -U kinvox`, which
defaults to database `kinvox` while the service creates `kinvox_test`, so the job log carries ~30
`FATAL: database "kinvox" does not exist` lines. The health check still passes and nothing depends
on it; adding `-d kinvox_test` would silence them.

## History: the block this page was created for

Between Phase 3 and 2026-10-01, `.github/workflows/ci.yml` never executed a single step on
GitHub-hosted runners.
This page records what was checked with the GitHub tooling available to this session, what
could not be checked, and the exact owner-side settings to look at. No application code was
changed to chase this; local runs remain the verification source (see the test and E2E
sections of `docs/EVALUATION_PHASE4.md`).

## Evidence

| Observation | Value |
|---|---|
| Workflow runs created for PR #1 | 9 (run numbers 1–9), event `pull_request`, all on `claude/kinvox-voice-auth-mvp-tem2f5` |
| Conclusion of every run | `failure` |
| Time from run creation to job completion | 2–5 s (e.g. run 9: created 18:53:22Z, both jobs completed 18:53:24–25Z) |
| Steps recorded per job | none (the jobs never reached `actions/checkout`) |
| Job logs | HTTP 404 for every job (no log was ever produced) |
| Runner label requested | `ubuntu-latest` (both jobs) |
| Workflow file accepted by GitHub | yes: runs and jobs are created with the right names, so the YAML parses and the trigger fires |
| Re-runs | one re-run was attempted in Phase 3 with the same result; none since (the instruction not to rerun repeatedly is respected) |

A job that is created, assigned no steps, and marked failed within seconds, with no log, is
the signature of a job that GitHub refuses **before** a runner is assigned. That happens when
Actions is disabled or restricted for the repository or organization, when the account has no
Actions minutes / a spending limit of $0 for a private repository, or when hosted runners are
not permitted by the organization's runner policy. A broken workflow file, a failing step, or a
missing secret all produce logs; this does not.

## What could not be checked from here

The GitHub tooling in this session exposes workflow runs, jobs and logs, but no endpoint for
`GET /repos/{owner}/{repo}/actions/permissions`, organization Actions policies, runner
groups, or billing. So the distinguishing question (which of the three causes above) cannot be
answered from this side.

## Owner checklist (in order of likelihood)

1. **Repository → Settings → Actions → General → "Actions permissions"**: must be
   "Allow all actions and reusable workflows" (or at least allow `actions/checkout`,
   `actions/setup-python`, `actions/setup-node`). If the repository is inside an organization,
   **Organization → Settings → Actions → General** must allow Actions for this repository.
2. **Billing → Plans and usage → Actions**: for a private repository, included minutes must not
   be exhausted and the Actions/Packages spending limit must not be $0 with usage at the cap. A
   $0 limit with no free minutes left fails jobs exactly like this.
3. **Organization → Settings → Actions → Runners / Runner groups**: GitHub-hosted runners must
   be enabled for the repository ("Allow GitHub-hosted runners" in the default runner group).
4. **Workflow permissions** (Settings → Actions → General → Workflow permissions): "Read
   repository contents" is sufficient for this workflow; this setting does not stop jobs from
   starting, so it is unlikely to be the cause, but it is listed for completeness.
5. **Fork / outside-collaborator approval**: the PR branch lives in the same repository, so
   "Require approval for all outside collaborators" should not apply, but if the pushes are
   attributed to an app or bot identity, check "Approval for running fork pull request
   workflows from contributors".

After changing a setting, re-run workflow run 9 once from the Actions tab (or push a commit);
if a job then shows steps and a log, CI is live and the Phase 4 test suites will run there.

## What the workflow does when it runs

Backend: pip install with CPU-only torch, `scripts/fetch_models.py --check-registry` (no
download), `pytest` on SQLite with fake models, `pytest` on the Postgres service, Alembic
upgrade/downgrade/upgrade with a schema-drift check, `scripts/check_calibration.py`.
Frontend: `npm ci` and `npm run build`. Real-model evaluation is deliberately not in CI.

## Local forever CI (authority)

GitHub Actions is **not** the verification authority (see `docs/DECISIONS.md` — CI local-only
forever). Run these on the draft branch tip before treating product/UI posture as intact:

```bash
cd backend
python3 -m venv .venv && . .venv/bin/activate   # required for check_hard_gates (imports decide → pydantic_settings)
pip install -r requirements-dev.txt             # or at least requirements.txt
python3 -m scripts.check_calibration app/authn/calibration.json   # CRV hard; frozen-hash advisory
python3 -m scripts.check_hard_gates                               # forever UI + CRV + decide() hard gates
```

**Deps note:** `check_calibration.py` is stdlib + local `app.authn` only and can run under bare `python3` once `sys.path` resolves. `check_hard_gates.py` imports the real `decide()` path and therefore needs the backend venv / `requirements.txt` (notably `pydantic_settings`). Bare `python3 -m scripts.check_hard_gates` fails closed with `ModuleNotFoundError: No module named 'pydantic_settings'` — that is an environment miss, not a green gate.

| Script | Role |
|---|---|
| `scripts/check_calibration.py` | Forge-owned. Hard-fails if any profile has `clone_resistance_validated` true (or malformed thresholds / unsafe validated status). Frozen-hash mismatch is **KNOWN-FAIL (advisory)** only — Phase 4 deliberate fail ACCEPTED (narrow); does **not** waive CRV. |
| `scripts/check_hard_gates.py` | Proof sibling. Forever hard-fails if: CRV is not false on every profile; real `decide()` with OTHERWISE-PASS fixtures on shipped CRV-false profiles returns `likely_authentic` or omits `clone_detection_unvalidated`; `Result.jsx` has a `likely_authentic` / `tone: 'verified'` outcome; UI copy claims verified caller, clone resistance as a product feature, or that a scammer/cloned voice won't know the family PIN; hang-up-and-call-back is missing from Path C / could_not_verify UX. Does **not** fail on frozen-hash mismatch. Synthetic `REPLAY_CLEAR` in the decide fixture is assert-only — physical-replay remains INSUFFICIENT DATA. |

Do not soften CRV. Do not treat advisory frozen-hash as a wholesale waive of `check_calibration.py`.

## Phase 6 check (2026-09-25, checked once)

**CI BLOCKED — OWNER ACTION REQUIRED.**

On PR #2 (branch `claude/kinvox-phase6-tem2f5`), every push produced `backend` and `frontend`
check runs with conclusion `failure`. Examples: run 36197054286, jobs 108275179131 and
108275179043.

Nothing inside the jobs explains the failure:
- the output title, summary and text are empty;
- the job-log download returns HTTP 404.

A job that ran and failed a step would have a log, so the jobs never reached a step. That is the
same account- or runner-level condition described above. It is not a test failure.

All suites are run locally and reported in `docs/EVALUATION_PHASE6.md`. The settings list above
still applies.
