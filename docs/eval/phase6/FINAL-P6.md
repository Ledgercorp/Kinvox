# Phase 6 final evaluation: both frozen champion tracks, scored once

Policy fingerprint `676dcf4cf8c9a079`, scored 2026-09-27T14:52:30Z. Source of every number: `FINAL-P6.json`.

| row | requirement | research (WavLM Group DRO) | deployment (Whisper matched+proj-DANN) |
|---|---|---|---|
| **G1** Genuine acceptance, clean | Wilson lower >= 90% | **NOT MET** — 0.899 (957/1065, 95 % CI 0.879–0.915) | **MET** — 0.922 (982/1065, 95 % CI 0.904–0.937) |
| **G2** Genuine acceptance, telephone | Wilson lower >= 80% | **NOT MET** — 0.280 (227/812, 95 % CI 0.250–0.311) | **NOT MET** — 0.287 (233/812, 95 % CI 0.257–0.319) |
| **G3** Genuine acceptance, VoIP | Wilson lower >= 85% | **NOT MET** — 0.751 (593/790, 95 % CI 0.719–0.780) | **NOT MET** — 0.784 (619/790, 95 % CI 0.753–0.811) |
| **G4** Genuine acceptance, noise+room | Wilson lower >= 75% | **NOT MET** — 0.582 (927/1593, 95 % CI 0.558–0.606) | **NOT MET** — 0.613 (976/1593, 95 % CI 0.589–0.636) |
| **F1** False warnings: genuine calls warned | Wilson upper <= 5 % of calls | **INSUFFICIENT DATA** — 0.000 (0/91, 95 % CI 0.000–0.041) | **INSUFFICIENT DATA** — 0.066 (6/91, 95 % CI 0.031–0.136) |
| **F2** Benign automation mislabelled | upper <= 1 % | **NOT MET** — 0.000 (0/60, 95 % CI 0.000–0.060) | **NOT MET** — 0.000 (0/60, 95 % CI 0.000–0.060) |
| **I1** Impostor acceptance, IDENTITY | Wilson upper <= 0.5% | **NOT MET** — 0.026 (275/10650, 95 % CI 0.023–0.029) | **NOT MET** — 0.027 (283/10650, 95 % CI 0.024–0.030) |
| **I2** Impostor acceptance, STANDARD | Wilson upper <= 2.0% | **NOT MET** — 0.041 (438/10650, 95 % CI 0.038–0.045) | **NOT MET** — 0.043 (455/10650, 95 % CI 0.039–0.047) |
| **A1** Held-out validated cloner (TriAAN-VC) | Wilson upper <= 5% | **NOT MET** — 0.102 (43/421, 95 % CI 0.077–0.135) | **NOT MET** — 0.152 (64/421, 95 % CI 0.121–0.189) |
| **A2** Worst unseen synthetic family vs all voiceprints | worst family Wilson upper <= 2 % | **MET** — worst = neuralhmm: 0.01286 (152/11820) | **MET** — worst = neuralhmm: 0.01311 (155/11820) |
| **A3** Seen-family clones, unseen speakers | Wilson upper <= 5% | **NOT MET** — 0.305 (178/583, 95 % CI 0.269–0.344) | **NOT MET** — 0.420 (245/583, 95 % CI 0.381–0.461) |
| **A4** Speaker-level compromise | point <= 10 %, bootstrap upper <= 25 % | **NOT MET** — 0.932 (55/59 speakers, boot 95 % 0.86–0.98) | **NOT MET** — 0.949 (56/59 speakers, boot 95 % 0.88–1.00) |
| **A5** Worst channel group, clone acceptance | Wilson upper <= 10 % | **NOT MET** — worst = noise: 0.167 (159/951) | **NOT MET** — worst = noise: 0.202 (192/951) |
| **T1** Median time to SUSPICIOUS | median <= 6 s | **NOT MET** — 11.5 | **NOT MET** — 14.5 |
| **T2** Clone calls SUSPICIOUS within 10 s | Wilson lower >= 80 % | **NOT MET** — 0.210 (29/138, 95 % CI 0.150–0.286) | **NOT MET** — 0.203 (28/138, 95 % CI 0.144–0.278) |
| **T3** Seconds fooled, p90 | p90 <= 15 s | **NOT MET** — 57.0 | **NOT MET** — 56.0 |
| **R1** Real-time kNN-VC accepted | Wilson upper <= 5% | **NOT MET** — 0.464 (52/112, 95 % CI 0.375–0.556) | **NOT MET** — 0.616 (69/112, 95 % CI 0.524–0.701) |
| **R2** Clone speaking the issued challenge | Wilson upper <= 5 % | **NOT MET** — 0.018 (3/163, 95 % CI 0.006–0.053) | **NOT MET** — 0.037 (6/163, 95 % CI 0.017–0.078) |
| **P1** Physical replay of genuine speech | Wilson upper <= 5 % | **INSUFFICIENT DATA** — – | **INSUFFICIENT DATA** — – |
| **P2** Physical replay of clone audio | Wilson upper <= 5 % | **INSUFFICIENT DATA** — – | **INSUFFICIENT DATA** — – |
| **D1** Worst final corpus: CM bona fide rejection | worst corpus <= 15 % | **INSUFFICIENT DATA** — worst = crema_d: 0.04225 (180/4260) | **INSUFFICIENT DATA** — worst = crema_d: 0.01526 (65/4260) |
| **D2** Calibration transfer | rejection in [2.5%, 10%] and impostor <= 2.0% | **NOT MET** — rejection 0.042, impostor 0.041 | **NOT MET** — rejection 0.015, impostor 0.043 |
| **X1** IDENTITY: held-out cloner | Wilson upper <= 2 % | **NOT MET** — 0.048 (20/421, 95 % CI 0.031–0.072) | **NOT MET** — 0.074 (31/421, 95 % CI 0.052–0.103) |
| **X2** GUARDIAN: held-out cloner | Wilson upper <= 1 % | **NOT MET** — 0.031 (13/421, 95 % CI 0.018–0.052) | **NOT MET** — 0.057 (24/421, 95 % CI 0.039–0.083) |
| **X3** GUARDIAN: genuine calls warned | Wilson upper <= 20 % | **INSUFFICIENT DATA** — 0.000 (0/91, 95 % CI 0.000–0.041) | **INSUFFICIENT DATA** — 0.066 (6/91, 95 % CI 0.031–0.136) |

Research: MET A2; INSUFFICIENT DATA F1, P1, P2, D1, X3; every other row NOT MET.
Deployment: MET G1, A2; INSUFFICIENT DATA F1, P1, P2, D1, X3; every other row NOT MET.

MB1 (mobile): research FAILS (331 MB int8), deployment PASSES (29 MB, 0.012 s per 2 s window on one thread).
