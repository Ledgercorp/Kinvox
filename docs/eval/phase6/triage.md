# Phase 6 development triage

Development data only (calib-a / dev-eval / train-val). Probe values are balanced-accuracy advantage over chance; dependence_ratio_vs_random = calib-a spoof EER after INLP-nulling the corpus subspace / EER after nulling the same number of random directions (near 1 = the spoof cue does not route through corpus identity; > 1.5 = guard fires).

| run | eer_calib_a | unseen_family_acceptance | worst_corpus_bonafide_rejection | corpus_probe_backbone | corpus_probe_projection | corpus_probe_embedding | construction_probe_embedding | dependence_ratio_vs_random | latency_ms_2s_4threads | promotable |
|---|---|---|---|---|---|---|---|---|---|---|
| whisper-plain-commercial-s61 | 0.2223 | 0.5816 | 0.3008 | 0.747 | - | 0.7061 | 0.4982 | - | 110 | False |
| whisper-balanced-commercial-s61 | 0.2143 | 0.6105 | 0.1836 | 0.747 | - | 0.7079 | 0.4984 | - | 110 | True |
| whisper-dann-commercial-s61 | 0.2614 | 0.7417 | 0.1992 | 0.747 | - | 0.7171 | 0.4974 | - | 110 | True |
| whisper-groupdro-commercial-s61 | 0.215 | 0.655 | 0.168 | 0.747 | - | 0.6946 | 0.4986 | - | 110 | True |
| whisper-plain-research-s61 | 0.2022 | 0.5826 | 0.2109 | 0.747 | - | 0.7043 | 0.4982 | - | 110 | False |
| whisper-balanced-research-s61 | 0.2047 | 0.5403 | 0.1758 | 0.747 | - | 0.7008 | 0.4982 | - | 110 | False |
| whisper-dann-research-s61 | 0.2283 | 0.6787 | 0.2383 | 0.747 | - | 0.6883 | 0.4955 | - | 110 | False |
| whisper-groupdro-research-s61 | 0.2196 | 0.5754 | 0.1367 | 0.747 | - | 0.7069 | 0.498 | - | 110 | False |
| hubert-plain-commercial-s61 | 0.2823 | 0.718 | 0.3008 | 0.7427 | - | 0.6676 | 0.488 | - | 180 | False |
| hubert-balanced-commercial-s61 | 0.2848 | 0.7748 | 0.2969 | 0.7427 | - | 0.6676 | 0.4848 | - | 180 | False |
| hubert-dann-commercial-s61 | 0.3024 | 0.7841 | 0.2695 | 0.7427 | - | 0.671 | 0.4821 | - | 180 | False |
| hubert-groupdro-commercial-s61 | 0.3111 | 0.78 | 0.13 | 0.7427 | - | 0.6572 | 0.4864 | - | 180 | True |
| hubert-plain-research-s61 | 0.2534 | 0.689 | 0.2812 | 0.7427 | - | 0.659 | 0.4894 | - | 180 | False |
| hubert-balanced-research-s61 | 0.2438 | 0.6436 | 0.1953 | 0.7427 | - | 0.6491 | 0.4898 | - | 180 | False |
| hubert-dann-research-s61 | 0.2848 | 0.7479 | 0.2734 | 0.7427 | - | 0.6755 | 0.4861 | - | 180 | False |
| hubert-groupdro-research-s61 | 0.2484 | 0.6446 | 0.1602 | 0.7427 | - | 0.6442 | 0.4897 | - | 180 | False |

## Not promotable

- **whisper-plain-commercial-s61**: worst-corpus rejection 0.30 > 0.2
- **whisper-plain-research-s61**: worst-corpus rejection 0.21 > 0.2
- **whisper-dann-research-s61**: worst-corpus rejection 0.24 > 0.2
- **hubert-plain-commercial-s61**: worst-corpus rejection 0.30 > 0.2; spoof separability depends on corpus (EER 0.28->0.49 after corpus nulling vs 0.28 after random nulling)
- **hubert-balanced-commercial-s61**: worst-corpus rejection 0.30 > 0.2
- **hubert-dann-commercial-s61**: worst-corpus rejection 0.27 > 0.2
- **hubert-plain-research-s61**: worst-corpus rejection 0.28 > 0.2; spoof separability depends on corpus (EER 0.26->0.40 after corpus nulling vs 0.26 after random nulling)
- **hubert-dann-research-s61**: worst-corpus rejection 0.27 > 0.2
