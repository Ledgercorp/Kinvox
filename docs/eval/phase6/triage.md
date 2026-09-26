# Phase 6 development triage

Development data only (calib-a / dev-eval / train-val). Probe values are balanced-accuracy advantage over chance; dependence_ratio_vs_random = calib-a spoof EER after INLP-nulling the corpus subspace / EER after nulling the same number of random directions (near 1 = the spoof cue does not route through corpus identity; > 1.5 = guard fires).

| run | eer_calib_a | unseen_family_acceptance | worst_corpus_bonafide_rejection | corpus_probe_backbone | corpus_probe_projection | corpus_probe_embedding | corpus_probe_natural_backbone | corpus_probe_natural_projection | corpus_probe_natural_embedding | construction_probe_embedding | dependence_ratio_vs_random | latency_ms_2s_4threads | promotable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whisper-plain-commercial-s61 | 0.2223 | 0.5816 | 0.3008 | 0.747 | - | 0.7061 | 0.4982 | - | 0.4325 | 0.4982 | 1.615 | 110 | False |
| whisper-balanced-commercial-s61 | 0.2143 | 0.6105 | 0.1836 | 0.747 | - | 0.7079 | 0.4982 | - | 0.4196 | 0.4984 | 1.656 | 110 | False |
| whisper-groupdro-commercial-s61 | 0.215 | 0.655 | 0.168 | 0.747 | - | 0.6946 | 0.4982 | - | 0.4045 | 0.4986 | 1.344 | 110 | True |
| whisper-plain-research-s61 | 0.2022 | 0.5826 | 0.2109 | 0.747 | - | 0.7043 | 0.4982 | - | 0.4248 | 0.4982 | 1.107 | 110 | False |
| whisper-balanced-research-s61 | 0.2047 | 0.5403 | 0.1758 | 0.747 | - | 0.7008 | 0.4982 | - | 0.4331 | 0.4982 | 1.48 | 110 | False |
| whisper-groupdro-research-s61 | 0.2196 | 0.5754 | 0.1367 | 0.747 | - | 0.7069 | 0.4982 | - | 0.4436 | 0.498 | 1.108 | 110 | False |
| hubert-plain-commercial-s61 | 0.2823 | 0.718 | 0.3008 | 0.7427 | - | 0.6676 | 0.4937 | - | 0.4181 | 0.488 | 1.713 | 180 | False |
| hubert-balanced-commercial-s61 | 0.2848 | 0.7748 | 0.2969 | 0.7427 | - | 0.6676 | 0.4937 | - | 0.3965 | 0.4848 | 1.375 | 180 | False |
| hubert-groupdro-commercial-s61 | 0.3111 | 0.78 | 0.13 | 0.7427 | - | 0.6572 | 0.4937 | - | 0.383 | 0.4864 | 0.99 | 180 | True |
| hubert-plain-research-s61 | 0.2534 | 0.689 | 0.2812 | 0.7427 | - | 0.659 | 0.4937 | - | 0.401 | 0.4894 | 1.533 | 180 | False |
| hubert-balanced-research-s61 | 0.2438 | 0.6436 | 0.1953 | 0.7427 | - | 0.6491 | 0.4937 | - | 0.374 | 0.4898 | 1.222 | 180 | False |
| hubert-groupdro-research-s61 | 0.2484 | 0.6446 | 0.1602 | 0.7427 | - | 0.6442 | 0.4937 | - | 0.3639 | 0.4897 | 1.437 | 180 | False |
| whisper-dann-commercial-s61 | 0.272 | 0.7128 | 0.3438 | 0.747 | - | 0.6823 | 0.4982 | - | 0.4023 | 0.4922 | 1.195 | 110 | False |
| whisper-dann-research-s61 | 0.2134 | 0.6405 | 0.2109 | 0.747 | - | 0.7091 | 0.4982 | - | 0.4386 | 0.4952 | 1.009 | 110 | False |
| whisper-proj_dann-commercial-s61 | 0.2491 | 0.6808 | 0.1523 | 0.747 | 0.7326 | 0.6944 | 0.4982 | 0.4752 | 0.4175 | 0.4919 | 1.068 | 110 | True |
| whisper-matched-commercial-s61 | 0.2274 | 0.8222 | 0.043 | 0.747 | - | 0.6949 | 0.4982 | - | 0.4129 | 0.496 | 1.198 | 110 | True |
| whisper-matched_plus-commercial-s61 | 0.1855 | 0.4814 | 0.2344 | 0.747 | - | 0.7003 | 0.4982 | - | 0.4394 | 0.4936 | 1.814 | 110 | False |
| whisper-matched_proj_dann-commercial-s61 | 0.1734 | 0.5878 | 0.1367 | 0.747 | 0.7351 | 0.6851 | 0.4982 | 0.4796 | 0.4142 | 0.491 | 1.068 | 110 | True |
| hubert-dann-commercial-s61 | 0.3058 | 0.782 | 0.1914 | 0.7427 | - | 0.7001 | 0.4937 | - | 0.4503 | 0.4883 | 0.991 | 180 | True |
| hubert-dann-research-s61 | 0.2841 | 0.751 | 0.2148 | 0.7427 | - | 0.6892 | 0.4937 | - | 0.4439 | 0.4872 | 1.033 | 180 | False |
| hubert-proj_dann-commercial-s61 | 0.2612 | 0.6209 | 0.2031 | 0.7427 | 0.6645 | 0.3768 | 0.4937 | 0.3772 | 0.2161 | 0.3792 | 1.252 | 180 | False |
| hubert-matched-commercial-s61 | 0.2621 | 0.6674 | 0.0508 | 0.7427 | - | 0.6056 | 0.4937 | - | 0.3159 | 0.4725 | 1.144 | 180 | True |
| hubert-matched_plus-commercial-s61 | 0.2786 | 0.7444 | 0.1423 | 0.7427 | - | 0.6728 | 0.4937 | - | 0.4073 | 0.4896 | 1.276 | 180 | True |
| hubert-matched_proj_dann-commercial-s61 | 0.2223 | 0.5176 | 0.1328 | 0.7427 | 0.6194 | 0.2762 | 0.4937 | 0.3269 | 0.1127 | 0.2887 | 1.887 | 180 | False |

## Not promotable

- **whisper-plain-commercial-s61**: worst-corpus rejection 0.30 > 0.2; spoof separability depends on corpus (EER 0.21->0.34 after corpus nulling vs 0.21 after random nulling)
- **whisper-balanced-commercial-s61**: spoof separability depends on corpus (EER 0.22->0.36 after corpus nulling vs 0.22 after random nulling)
- **whisper-plain-research-s61**: worst-corpus rejection 0.21 > 0.2
- **hubert-plain-commercial-s61**: worst-corpus rejection 0.30 > 0.2; spoof separability depends on corpus (EER 0.28->0.49 after corpus nulling vs 0.28 after random nulling)
- **hubert-balanced-commercial-s61**: worst-corpus rejection 0.30 > 0.2
- **hubert-plain-research-s61**: worst-corpus rejection 0.28 > 0.2; spoof separability depends on corpus (EER 0.26->0.40 after corpus nulling vs 0.26 after random nulling)
- **whisper-dann-commercial-s61**: worst-corpus rejection 0.34 > 0.2
- **whisper-dann-research-s61**: worst-corpus rejection 0.21 > 0.2
- **whisper-matched_plus-commercial-s61**: worst-corpus rejection 0.23 > 0.2; spoof separability depends on corpus (EER 0.19->0.35 after corpus nulling vs 0.19 after random nulling)
- **hubert-dann-research-s61**: worst-corpus rejection 0.21 > 0.2
- **hubert-proj_dann-commercial-s61**: worst-corpus rejection 0.20 > 0.2
- **hubert-matched_proj_dann-commercial-s61**: spoof separability depends on corpus (EER 0.22->0.42 after corpus nulling vs 0.22 after random nulling)
