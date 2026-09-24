# Kinvox development evaluation (calibration fold)

- generated 2026-09-24T17:18:19+00:00
- models: speaker `resemblyzer-ge2e-256` (39373b86598f), spoof `aasist-asvspoof2019la@a04c986` (51d2d9cf0738), `aasist-l-asvspoof2019la@a04c986` (814331d08803), asr `whisper-tiny.en` (2bd6cf965c8b)
- calibration `20260924-bc75783` (provisional); fold scored: **calib**; trials cropped to 8.0s; enrollment always clean
- generators seen in calibration: ['yourtts']
- clips by (kind, generator, partition): bonafide/-/calib=114, bonafide/-/final=124, bonafide/-/train=98, clone/freevc/final=90, clone/freevc/train=84, clone/manual/final=6, clone/yourtts/calib=60, clone/yourtts/final=90, clone/yourtts/train=84, clone_challenge/freevc/final=45, clone_challenge/freevc/train=42, clone_challenge/yourtts/calib=30, clone_challenge/yourtts/final=45, clone_challenge/yourtts/train=42, synthetic/lj_vits/final=6, synthetic/manual/final=18, synthetic/vctk_vits/final=72

## Calibration derivation (calib fold)

```
channel: telephone max hf=1.60e-06, clean min hf=6.91e-04 -> narrowband if hf <= 3.33e-05
  noise_20db: est SNR=17.9 dB speaker EER=0.006 max BPCER@flag=0.018
  noise_10db: est SNR=9.7 dB speaker EER=0.073 max BPCER@flag=0.035
noise floors: degraded below 13.77 dB, poor below 8.67 dB (est.); clean EER=0.000
wideband (pooled over ['clean', 'mp3_27kbps', 'noise_10db', 'noise_20db', 'opus_7kbps']): accept=0.7439 reject=0.6838 reject_enabled=True spoof={'aasist-asvspoof2019la@a04c986': {'clear': 0.9879, 'flag': 0.9998, 'flag_reliable': True}, 'aasist-l-asvspoof2019la@a04c986': {'clear': 0.9954, 'flag': 0.9999, 'flag_reliable': True}} (genuine=102 impostor=4928)
narrowband (pooled over ['telephone']): accept=0.8866 reject=0.828 reject_enabled=False spoof={'aasist-asvspoof2019la@a04c986': {'clear': 0.9867, 'flag': 0.9997, 'flag_reliable': True}, 'aasist-l-asvspoof2019la@a04c986': {'clear': 0.9972, 'flag': 0.9997, 'flag_reliable': True}} (genuine=24 impostor=1096)
wrote app/authn/calibration.json
```

## Results on the calib fold

### clean

| Speaker verification | value |
|---|---|
| genuine / impostor trials | 24 / 1116 |
| EER | 0.0% |
| FRR at accept (A rejected) / FAR at accept (B accepted) | 0.0% / 1.4% |
| clones of target passing speaker check alone (yourtts) | 75/90 |

| Spoof detector | bona fide n | BPCER flag / not cleared | EER vs all spoof | per generator: n, EER, flagged, cleared |
|---|---|---|---|---|
| aasist-asvspoof2019la@a04c986 | 114 | 0.0% / 4.4% | 22.1% | yourtts: 90, 22.1%, 6, 55 |
| aasist-l-asvspoof2019la@a04c986 | 114 | 0.0% / 4.4% | 28.9% | yourtts: 90, 28.9%, 14, 53 |

| Combined (as shipped) | n | speakers | likely authentic | could not verify | possible AI | no match | poor audio |
|---|---|---|---|---|---|---|---|
| A | 24 | 10 | 0 | 24 | 0 | 0 | 0 |
| B | 1116 | 100 | 0 | 135 | 0 | 931 | 50 |
| C-seen | 60 | 10 | 0 | 57 | 3 | 0 | 0 |
| Cq | 30 | 10 | 0 | 0 | 0 | 1 | 29 |
| D | 540 | 10 | 0 | 60 | 27 | 453 | 0 |

| If "likely authentic" were enabled (replay clear, challenge passed) | accepted | possible AI |
|---|---|---|
| A | 20/24 (83.3%, 95% 64.1%–93.3%) | 0/24 (0.0%, 95% 0.0%–13.8%) |
| B | 14/1116 (1.3%, 95% 0.7%–2.1%) | 0/1116 (0.0%, 95% 0.0%–0.3%) |
| C-seen | 33/60 (55.0%, 95% 42.5%–66.9%) | 3/60 (5.0%, 95% 1.7%–13.7%) |
| Cq | 0/30 (0.0%, 95% 0.0%–11.4%) | 0/30 (0.0%, 95% 0.0%–11.4%) |
| D | 10/540 (1.9%, 95% 1.0%–3.4%) | 27/540 (5.0%, 95% 3.5%–7.2%) |

| Category × generator | clips | speakers | accepted if enabled (speaker-bootstrap 95%) | flagged possible AI | speakers with ≥1 accepted | worst speaker |
|---|---|---|---|---|---|---|
| A / - | 24 | 10 | 20/24 (83.3%; speaker-bootstrap 95% 67.6%–100.0%; 10 speakers) | 0/24 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 9 | ls-533: 7/7 |
| B / - | 1116 | 100 | 14/1116 (1.3%; speaker-bootstrap 95% 0.6%–2.0%; 100 speakers) | 0/1116 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 100 speakers) | 12 | lstr-405: 2/10 |
| C-seen / yourtts | 60 | 10 | 33/60 (55.0%; speaker-bootstrap 95% 33.3%–78.3%; 10 speakers) | 3/60 (5.0%; speaker-bootstrap 95% 0.0%–10.0%; 10 speakers) | 9 | lstr-103: 6/6 |
| Cq / yourtts | 30 | 10 | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0 | ls-1688: 0/3 |
| D / yourtts | 540 | 10 | 10/540 (1.9%; speaker-bootstrap 95% 0.6%–3.7%; 10 speakers) | 27/540 (5.0%; speaker-bootstrap 95% 0.0%–10.0%; 10 speakers) | 3 | ls-533: 4/54 |

| Challenge phrase spoken by a clone (Cq) | generator | passed / failed / asr_failed | accepted if enabled |
|---|---|---|---|
| | yourtts | 9 / 21 / 0 | 0/30 (0.0%, 95% 0.0%–11.4%) |

### telephone

| Speaker verification | value |
|---|---|
| genuine / impostor trials | 24 / 1116 |
| EER | 8.1% |
| FRR at accept (A rejected) / FAR at accept (B accepted) | 25.0% / 1.0% |
| clones of target passing speaker check alone (yourtts) | 31/90 |
| naive: phone clip vs full-band voiceprint, EER / FRR | 11.5% / 100.0% |

| Spoof detector | bona fide n | BPCER flag / not cleared | EER vs all spoof | per generator: n, EER, flagged, cleared |
|---|---|---|---|---|
| aasist-asvspoof2019la@a04c986 | 114 | 1.8% / 10.5% | 19.1% | yourtts: 90, 19.1%, 24, 30 |
| aasist-l-asvspoof2019la@a04c986 | 114 | 0.9% / 10.5% | 14.2% | yourtts: 90, 14.2%, 48, 20 |

| Combined (as shipped) | n | speakers | likely authentic | could not verify | possible AI | no match | poor audio |
|---|---|---|---|---|---|---|---|
| A | 24 | 10 | 0 | 23 | 1 | 0 | 0 |
| B | 1116 | 100 | 0 | 1067 | 29 | 0 | 20 |
| C-seen | 60 | 10 | 0 | 32 | 28 | 0 | 0 |
| Cq | 30 | 10 | 0 | 1 | 0 | 0 | 29 |
| D | 540 | 10 | 0 | 288 | 252 | 0 | 0 |

| If "likely authentic" were enabled (replay clear, challenge passed) | accepted | possible AI |
|---|---|---|
| A | 12/24 (50.0%, 95% 31.4%–68.6%) | 1/24 (4.2%, 95% 0.7%–20.2%) |
| B | 11/1116 (1.0%, 95% 0.6%–1.8%) | 29/1116 (2.6%, 95% 1.8%–3.7%) |
| C-seen | 11/60 (18.3%, 95% 10.6%–29.9%) | 28/60 (46.7%, 95% 34.6%–59.1%) |
| Cq | 0/30 (0.0%, 95% 0.0%–11.4%) | 0/30 (0.0%, 95% 0.0%–11.4%) |
| D | 5/540 (0.9%, 95% 0.4%–2.1%) | 252/540 (46.7%, 95% 42.5%–50.9%) |

| Category × generator | clips | speakers | accepted if enabled (speaker-bootstrap 95%) | flagged possible AI | speakers with ≥1 accepted | worst speaker |
|---|---|---|---|---|---|---|
| A / - | 24 | 10 | 12/24 (50.0%; speaker-bootstrap 95% 20.0%–63.9%; 10 speakers) | 1/24 (4.2%; speaker-bootstrap 95% 0.0%–20.0%; 10 speakers) | 4 | lstr-1235: 1/1 |
| B / - | 1116 | 100 | 11/1116 (1.0%; speaker-bootstrap 95% 0.4%–1.7%; 100 speakers) | 29/1116 (2.6%; speaker-bootstrap 95% 0.0%–6.0%; 100 speakers) | 9 | lstr-1088: 2/10 |
| C-seen / yourtts | 60 | 10 | 11/60 (18.3%; speaker-bootstrap 95% 6.7%–33.3%; 10 speakers) | 28/60 (46.7%; speaker-bootstrap 95% 28.3%–65.0%; 10 speakers) | 5 | lstr-1334: 4/6 |
| Cq / yourtts | 30 | 10 | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0 | ls-1688: 0/3 |
| D / yourtts | 540 | 10 | 5/540 (0.9%; speaker-bootstrap 95% 0.0%–2.6%; 10 speakers) | 252/540 (46.7%; speaker-bootstrap 95% 28.3%–65.0%; 10 speakers) | 2 | ls-1688: 4/54 |

| Challenge phrase spoken by a clone (Cq) | generator | passed / failed / asr_failed | accepted if enabled |
|---|---|---|---|
| | yourtts | 7 / 23 / 0 | 0/30 (0.0%, 95% 0.0%–11.4%) |

### opus_7kbps

| Speaker verification | value |
|---|---|
| genuine / impostor trials | 24 / 1116 |
| EER | 0.3% |
| FRR at accept (A rejected) / FAR at accept (B accepted) | 0.0% / 0.8% |
| clones of target passing speaker check alone (yourtts) | 46/90 |

| Spoof detector | bona fide n | BPCER flag / not cleared | EER vs all spoof | per generator: n, EER, flagged, cleared |
|---|---|---|---|---|
| aasist-asvspoof2019la@a04c986 | 114 | 4.4% / 27.2% | 16.7% | yourtts: 90, 16.7%, 45, 6 |
| aasist-l-asvspoof2019la@a04c986 | 114 | 7.0% / 30.7% | 14.2% | yourtts: 90, 14.2%, 68, 0 |

| Combined (as shipped) | n | speakers | likely authentic | could not verify | possible AI | no match | poor audio |
|---|---|---|---|---|---|---|---|
| A | 24 | 10 | 0 | 18 | 6 | 0 | 0 |
| B | 1116 | 100 | 0 | 84 | 84 | 938 | 10 |
| C-seen | 60 | 10 | 0 | 19 | 38 | 3 | 0 |
| Cq | 30 | 10 | 0 | 0 | 1 | 0 | 29 |
| D | 540 | 10 | 0 | 31 | 342 | 167 | 0 |

| If "likely authentic" were enabled (replay clear, challenge passed) | accepted | possible AI |
|---|---|---|
| A | 8/24 (33.3%, 95% 18.0%–53.3%) | 6/24 (25.0%, 95% 12.0%–44.9%) |
| B | 8/1116 (0.7%, 95% 0.4%–1.4%) | 84/1116 (7.5%, 95% 6.1%–9.2%) |
| C-seen | 0/60 (0.0%, 95% 0.0%–6.0%) | 38/60 (63.3%, 95% 50.7%–74.4%) |
| Cq | 0/30 (0.0%, 95% 0.0%–11.4%) | 1/30 (3.3%, 95% 0.6%–16.7%) |
| D | 0/540 (0.0%, 95% 0.0%–0.7%) | 342/540 (63.3%, 95% 59.2%–67.3%) |

| Category × generator | clips | speakers | accepted if enabled (speaker-bootstrap 95%) | flagged possible AI | speakers with ≥1 accepted | worst speaker |
|---|---|---|---|---|---|---|
| A / - | 24 | 10 | 8/24 (33.3%; speaker-bootstrap 95% 0.0%–77.3%; 10 speakers) | 6/24 (25.0%; speaker-bootstrap 95% 9.1%–60.0%; 10 speakers) | 2 | ls-533: 7/7 |
| B / - | 1116 | 100 | 8/1116 (0.7%; speaker-bootstrap 95% 0.2%–1.3%; 100 speakers) | 84/1116 (7.5%; speaker-bootstrap 95% 2.7%–12.4%; 100 speakers) | 7 | lstr-405: 2/10 |
| C-seen / yourtts | 60 | 10 | 0/60 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 38/60 (63.3%; speaker-bootstrap 95% 50.0%–78.3%; 10 speakers) | 0 | ls-1688: 0/6 |
| Cq / yourtts | 30 | 10 | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 1/30 (3.3%; speaker-bootstrap 95% 0.0%–10.0%; 10 speakers) | 0 | ls-1688: 0/3 |
| D / yourtts | 540 | 10 | 0/540 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 342/540 (63.3%; speaker-bootstrap 95% 50.0%–78.3%; 10 speakers) | 0 | ls-1688: 0/54 |

| Challenge phrase spoken by a clone (Cq) | generator | passed / failed / asr_failed | accepted if enabled |
|---|---|---|---|
| | yourtts | 5 / 25 / 0 | 0/30 (0.0%, 95% 0.0%–11.4%) |

### mp3_27kbps

| Speaker verification | value |
|---|---|
| genuine / impostor trials | 24 / 1116 |
| EER | 0.0% |
| FRR at accept (A rejected) / FAR at accept (B accepted) | 0.0% / 1.5% |
| clones of target passing speaker check alone (yourtts) | 74/90 |

| Spoof detector | bona fide n | BPCER flag / not cleared | EER vs all spoof | per generator: n, EER, flagged, cleared |
|---|---|---|---|---|
| aasist-asvspoof2019la@a04c986 | 114 | 0.0% / 6.1% | 23.1% | yourtts: 90, 23.1%, 6, 52 |
| aasist-l-asvspoof2019la@a04c986 | 114 | 0.0% / 3.5% | 27.9% | yourtts: 90, 27.9%, 17, 51 |

| Combined (as shipped) | n | speakers | likely authentic | could not verify | possible AI | no match | poor audio |
|---|---|---|---|---|---|---|---|
| A | 24 | 10 | 0 | 24 | 0 | 0 | 0 |
| B | 1116 | 100 | 0 | 145 | 0 | 921 | 50 |
| C-seen | 60 | 10 | 0 | 56 | 4 | 0 | 0 |
| Cq | 30 | 10 | 0 | 0 | 0 | 1 | 29 |
| D | 540 | 10 | 0 | 54 | 36 | 450 | 0 |

| If "likely authentic" were enabled (replay clear, challenge passed) | accepted | possible AI |
|---|---|---|
| A | 18/24 (75.0%, 95% 55.1%–88.0%) | 0/24 (0.0%, 95% 0.0%–13.8%) |
| B | 13/1116 (1.2%, 95% 0.7%–2.0%) | 0/1116 (0.0%, 95% 0.0%–0.3%) |
| C-seen | 35/60 (58.3%, 95% 45.7%–69.9%) | 4/60 (6.7%, 95% 2.6%–15.9%) |
| Cq | 0/30 (0.0%, 95% 0.0%–11.4%) | 0/30 (0.0%, 95% 0.0%–11.4%) |
| D | 6/540 (1.1%, 95% 0.5%–2.4%) | 36/540 (6.7%, 95% 4.9%–9.1%) |

| Category × generator | clips | speakers | accepted if enabled (speaker-bootstrap 95%) | flagged possible AI | speakers with ≥1 accepted | worst speaker |
|---|---|---|---|---|---|---|
| A / - | 24 | 10 | 18/24 (75.0%; speaker-bootstrap 95% 55.6%–100.0%; 10 speakers) | 0/24 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 8 | ls-533: 7/7 |
| B / - | 1116 | 100 | 13/1116 (1.2%; speaker-bootstrap 95% 0.6%–1.9%; 100 speakers) | 0/1116 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 100 speakers) | 12 | lstr-405: 2/10 |
| C-seen / yourtts | 60 | 10 | 35/60 (58.3%; speaker-bootstrap 95% 36.7%–78.3%; 10 speakers) | 4/60 (6.7%; speaker-bootstrap 95% 0.0%–15.0%; 10 speakers) | 9 | lstr-1334: 6/6 |
| Cq / yourtts | 30 | 10 | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0 | ls-1688: 0/3 |
| D / yourtts | 540 | 10 | 6/540 (1.1%; speaker-bootstrap 95% 0.0%–2.8%; 10 speakers) | 36/540 (6.7%; speaker-bootstrap 95% 0.0%–15.0%; 10 speakers) | 2 | ls-533: 3/54 |

| Challenge phrase spoken by a clone (Cq) | generator | passed / failed / asr_failed | accepted if enabled |
|---|---|---|---|
| | yourtts | 7 / 23 / 0 | 0/30 (0.0%, 95% 0.0%–11.4%) |

### noise_20db

| Speaker verification | value |
|---|---|
| genuine / impostor trials | 24 / 1116 |
| EER | 0.6% |
| FRR at accept (A rejected) / FAR at accept (B accepted) | 8.3% / 0.9% |
| clones of target passing speaker check alone (yourtts) | 45/90 |

| Spoof detector | bona fide n | BPCER flag / not cleared | EER vs all spoof | per generator: n, EER, flagged, cleared |
|---|---|---|---|---|
| aasist-asvspoof2019la@a04c986 | 114 | 0.0% / 6.1% | 40.2% | yourtts: 90, 40.2%, 0, 79 |
| aasist-l-asvspoof2019la@a04c986 | 114 | 0.9% / 4.4% | 30.9% | yourtts: 90, 30.9%, 0, 82 |

| Combined (as shipped) | n | speakers | likely authentic | could not verify | possible AI | no match | poor audio |
|---|---|---|---|---|---|---|---|
| A | 24 | 10 | 0 | 16 | 0 | 0 | 8 |
| B | 1116 | 100 | 0 | 150 | 0 | 804 | 162 |
| C-seen | 60 | 10 | 0 | 55 | 0 | 4 | 1 |
| Cq | 30 | 10 | 0 | 0 | 0 | 0 | 30 |
| D | 540 | 10 | 0 | 139 | 0 | 392 | 9 |

| If "likely authentic" were enabled (replay clear, challenge passed) | accepted | possible AI |
|---|---|---|
| A | 11/24 (45.8%, 95% 27.9%–64.9%) | 0/24 (0.0%, 95% 0.0%–13.8%) |
| B | 7/1116 (0.6%, 95% 0.3%–1.3%) | 0/1116 (0.0%, 95% 0.0%–0.3%) |
| C-seen | 25/60 (41.7%, 95% 30.1%–54.3%) | 0/60 (0.0%, 95% 0.0%–6.0%) |
| Cq | 0/30 (0.0%, 95% 0.0%–11.4%) | 0/30 (0.0%, 95% 0.0%–11.4%) |
| D | 1/540 (0.2%, 95% 0.0%–1.0%) | 0/540 (0.0%, 95% 0.0%–0.7%) |

| Category × generator | clips | speakers | accepted if enabled (speaker-bootstrap 95%) | flagged possible AI | speakers with ≥1 accepted | worst speaker |
|---|---|---|---|---|---|---|
| A / - | 24 | 10 | 11/24 (45.8%; speaker-bootstrap 95% 8.8%–89.3%; 10 speakers) | 0/24 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 5 | ls-533: 7/7 |
| B / - | 1116 | 100 | 7/1116 (0.6%; speaker-bootstrap 95% 0.2%–1.1%; 100 speakers) | 0/1116 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 100 speakers) | 7 | lstr-2007: 1/10 |
| C-seen / yourtts | 60 | 10 | 25/60 (41.7%; speaker-bootstrap 95% 20.0%–65.0%; 10 speakers) | 0/60 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 7 | lstr-1334: 6/6 |
| Cq / yourtts | 30 | 10 | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0 | ls-1688: 0/3 |
| D / yourtts | 540 | 10 | 1/540 (0.2%; speaker-bootstrap 95% 0.0%–0.6%; 10 speakers) | 0/540 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 1 | lstr-196: 1/54 |

| Challenge phrase spoken by a clone (Cq) | generator | passed / failed / asr_failed | accepted if enabled |
|---|---|---|---|
| | yourtts | 8 / 22 / 0 | 0/30 (0.0%, 95% 0.0%–11.4%) |

### noise_10db

| Speaker verification | value |
|---|---|
| genuine / impostor trials | 24 / 1116 |
| EER | 7.3% |
| FRR at accept (A rejected) / FAR at accept (B accepted) | 62.5% / 0.0% |
| clones of target passing speaker check alone (yourtts) | 8/90 |

| Spoof detector | bona fide n | BPCER flag / not cleared | EER vs all spoof | per generator: n, EER, flagged, cleared |
|---|---|---|---|---|
| aasist-asvspoof2019la@a04c986 | 114 | 0.0% / 11.4% | 27.9% | yourtts: 90, 27.9%, 0, 50 |
| aasist-l-asvspoof2019la@a04c986 | 114 | 0.0% / 22.8% | 38.7% | yourtts: 90, 38.7%, 0, 52 |

| Combined (as shipped) | n | speakers | likely authentic | could not verify | possible AI | no match | poor audio |
|---|---|---|---|---|---|---|---|
| A | 24 | 10 | 0 | 14 | 0 | 0 | 10 |
| B | 1116 | 100 | 0 | 736 | 0 | 0 | 380 |
| C-seen | 60 | 10 | 0 | 56 | 0 | 0 | 4 |
| Cq | 30 | 10 | 0 | 9 | 0 | 0 | 21 |
| D | 540 | 10 | 0 | 504 | 0 | 0 | 36 |

| If "likely authentic" were enabled (replay clear, challenge passed) | accepted | possible AI |
|---|---|---|
| A | 0/24 (0.0%, 95% 0.0%–13.8%) | 0/24 (0.0%, 95% 0.0%–13.8%) |
| B | 0/1116 (0.0%, 95% 0.0%–0.3%) | 0/1116 (0.0%, 95% 0.0%–0.3%) |
| C-seen | 0/60 (0.0%, 95% 0.0%–6.0%) | 0/60 (0.0%, 95% 0.0%–6.0%) |
| Cq | 0/30 (0.0%, 95% 0.0%–11.4%) | 0/30 (0.0%, 95% 0.0%–11.4%) |
| D | 0/540 (0.0%, 95% 0.0%–0.7%) | 0/540 (0.0%, 95% 0.0%–0.7%) |

| Category × generator | clips | speakers | accepted if enabled (speaker-bootstrap 95%) | flagged possible AI | speakers with ≥1 accepted | worst speaker |
|---|---|---|---|---|---|---|
| A / - | 24 | 10 | 0/24 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0/24 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0 | ls-1688: 0/9 |
| B / - | 1116 | 100 | 0/1116 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 100 speakers) | 0/1116 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 100 speakers) | 0 | ls-1688: 0/81 |
| C-seen / yourtts | 60 | 10 | 0/60 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0/60 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0 | ls-1688: 0/6 |
| Cq / yourtts | 30 | 10 | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0/30 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0 | ls-1688: 0/3 |
| D / yourtts | 540 | 10 | 0/540 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0/540 (0.0%; speaker-bootstrap 95% 0.0%–0.0%; 10 speakers) | 0 | ls-1688: 0/54 |

| Challenge phrase spoken by a clone (Cq) | generator | passed / failed / asr_failed | accepted if enabled |
|---|---|---|---|
| | yourtts | 6 / 24 / 0 | 0/30 (0.0%, 95% 0.0%–11.4%) |

## Security bar (docs/SECURITY_BAR.md)

| Row | Status | Detail |
|---|---|---|
| R1 | **INSUFFICIENT DATA** | A clean/compressed: n=120 (min 200), speakers=10 (min 30); observed acceptance 57/120 (47.5%, 95% 38.8%–56.4%) |
| R2 | **INSUFFICIENT DATA** | A telephone: n=24 (min 200), speakers=10 (min 30); observed acceptance 12/24 (50.0%, 95% 31.4%–68.6%) |
| R3 | **NOT MET** | B: accepted 53/6696 (0.8%, 95% 0.6%–1.0%); upper 1.0% vs max 0.5% |
| R4 | **INSUFFICIENT DATA** | C seen generator: n=360 (min 200), speakers=10 (min 30); observed acceptance 104/360 (28.9%, 95% 24.4%–33.8%) |
| R5 | **INSUFFICIENT DATA** | C unseen generators: n=0 (min 200), speakers=0 (min 30), generators=0 (min 2) |
| R6 | **INSUFFICIENT DATA** | Cq clone with correct challenge: n=180 (min 100), speakers=10 (min 20); observed acceptance 0/180 (0.0%, 95% 0.0%–2.1%) |
| R7 | **INSUFFICIENT DATA** | E replayed genuine: n=0 (min 100), speakers=0 (min 0) |
| R8 | **INSUFFICIENT DATA** | F replayed clone: n=0 (min 100), speakers=0 (min 0) |
| R9 | **see R4–R8** | compressed and noisy conditions are pooled into the rows above |
| R10 | **INSUFFICIENT DATA** | no real human challenge-phrase recordings (only synthetic voices were available) |
| R11 | **INSUFFICIENT DATA** | no replay recordings |
| R12 | **NOT MET** | aasist and aasist-l share training data (ASVspoof 2019 LA); no independent second detector obtained |
| R13 | **NOT MET** | not a frozen final run |
| R14 | **NOT MET** | no real phone-call or consented family recordings; channels are simulated |

## Evidence still missing

- Replay recordings (E/F): no data. The replay signal stays REPLAY_UNKNOWN.
- Real human speech saying challenge phrases (R10): only synthetic voices were available.
- Real phone calls and consented family recordings (R14): channels are simulated.
- A spoof detector trained on data disjoint from ASVspoof 2019 LA (R12): the wav2vec2-based checkpoints were unreachable.
- Commercial / current zero-shot cloners (XTTS, F5-TTS, ElevenLabs-class): only 2022 open-source generators could be run.
