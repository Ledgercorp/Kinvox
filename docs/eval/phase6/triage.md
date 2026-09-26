# Phase 6 development triage

Development data only (calib-a / dev-eval / train-val). Probe values are balanced-accuracy advantage over chance; dependence_ratio_vs_random = calib-a spoof EER after INLP-nulling the corpus subspace / EER after nulling the same number of random directions (near 1 = the spoof cue does not route through corpus identity; > 1.5 = guard fires).

| run | eer_calib_a | unseen_family_acceptance | worst_corpus_bonafide_rejection | corpus_probe_backbone | corpus_probe_projection | corpus_probe_embedding | corpus_probe_natural_backbone | corpus_probe_natural_projection | corpus_probe_natural_embedding | construction_probe_embedding | dependence_ratio_vs_random | latency_ms_2s_4threads | promotable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whisper-plain-commercial-s61 | 0.2223 | 0.6959 | 0.3008 | 0.747 | - | 0.7061 | 0.4982 | - | 0.4325 | 0.4982 | 1.615 | 110 | False |
| whisper-balanced-commercial-s61 | 0.2143 | 0.7423 | 0.1836 | 0.747 | - | 0.7079 | 0.4982 | - | 0.4196 | 0.4984 | 1.656 | 110 | False |
| whisper-groupdro-commercial-s61 | 0.215 | 0.8015 | 0.168 | 0.747 | - | 0.6946 | 0.4982 | - | 0.4045 | 0.4986 | 1.344 | 110 | True |
| whisper-plain-research-s61 | 0.2022 | 0.6675 | 0.2109 | 0.747 | - | 0.7043 | 0.4982 | - | 0.4248 | 0.4982 | 1.107 | 110 | False |
| whisper-balanced-research-s61 | 0.2047 | 0.683 | 0.1758 | 0.747 | - | 0.7008 | 0.4982 | - | 0.4331 | 0.4982 | 1.48 | 110 | False |
| whisper-groupdro-research-s61 | 0.2196 | 0.7268 | 0.1367 | 0.747 | - | 0.7069 | 0.4982 | - | 0.4436 | 0.498 | 1.108 | 110 | False |
| hubert-plain-commercial-s61 | 0.2823 | 0.817 | 0.3008 | 0.7427 | - | 0.6676 | 0.4937 | - | 0.4181 | 0.488 | 1.713 | 180 | False |
| hubert-balanced-commercial-s61 | 0.2848 | 0.8196 | 0.2969 | 0.7427 | - | 0.6676 | 0.4937 | - | 0.3965 | 0.4848 | 1.375 | 180 | False |
| hubert-groupdro-commercial-s61 | 0.3111 | 0.8015 | 0.13 | 0.7427 | - | 0.6572 | 0.4937 | - | 0.383 | 0.4864 | 0.99 | 180 | True |
| hubert-plain-research-s61 | 0.2534 | 0.7371 | 0.2812 | 0.7427 | - | 0.659 | 0.4937 | - | 0.401 | 0.4894 | 1.533 | 180 | False |
| hubert-balanced-research-s61 | 0.2438 | 0.6933 | 0.1953 | 0.7427 | - | 0.6491 | 0.4937 | - | 0.374 | 0.4898 | 1.222 | 180 | False |
| hubert-groupdro-research-s61 | 0.2484 | 0.6446 | 0.1602 | 0.7427 | - | 0.6442 | 0.4937 | - | 0.3639 | 0.4897 | 1.437 | 180 | False |
| whisper-dann-commercial-s61 | 0.272 | 0.7128 | 0.3438 | 0.747 | - | 0.6823 | 0.4982 | - | 0.4023 | 0.4922 | 1.201 | 110 | False |
| whisper-dann-research-s61 | 0.2134 | 0.6405 | 0.2109 | 0.747 | - | 0.7091 | 0.4982 | - | 0.4386 | 0.4952 | 1.017 | 110 | False |
| whisper-proj_dann-commercial-s61 | 0.2491 | 0.7371 | 0.1523 | 0.747 | 0.7326 | 0.6944 | 0.4982 | 0.4752 | 0.4175 | 0.4919 | 1.066 | 110 | True |
| whisper-matched-commercial-s61 | 0.2274 | 0.9833 | 0.043 | 0.747 | - | 0.6949 | 0.4982 | - | 0.4129 | 0.496 | 1.198 | 110 | True |
| whisper-matched_plus-commercial-s61 | 0.1855 | 0.4814 | 0.2344 | 0.747 | - | 0.7003 | 0.4982 | - | 0.4394 | 0.4936 | 1.814 | 110 | False |
| whisper-matched_proj_dann-commercial-s61 | 0.1734 | 0.5878 | 0.1367 | 0.747 | 0.7351 | 0.6851 | 0.4982 | 0.4796 | 0.4142 | 0.491 | 1.068 | 110 | True |
| hubert-dann-commercial-s61 | 0.3058 | 0.817 | 0.1914 | 0.7427 | - | 0.7001 | 0.4937 | - | 0.4503 | 0.4883 | 0.988 | 180 | True |
| hubert-dann-research-s61 | 0.2841 | 0.751 | 0.2148 | 0.7427 | - | 0.6892 | 0.4937 | - | 0.4439 | 0.4872 | 1.03 | 180 | False |
| wavlm-plain-commercial-s61 | 0.1638 | 0.3419 | 0.293 | 0.7461 | - | 0.6882 | 0.4962 | - | 0.4452 | 0.4899 | 0.913 | 550 | False |
| wavlm-balanced-commercial-s61 | 0.1873 | 0.9427 | 0.1559 | 0.7461 | - | 0.6689 | 0.4962 | - | 0.4341 | 0.4832 | 1.242 | 550 | True |
| wavlm-dann-commercial-s61 | 0.188 | 0.9427 | 0.1535 | 0.7461 | - | 0.6876 | 0.4962 | - | 0.4488 | 0.4887 | 0.807 | 550 | True |
| wavlm-groupdro-commercial-s61 | 0.1569 | 0.3017 | 0.1484 | 0.7461 | - | 0.6028 | 0.4962 | - | 0.3646 | 0.4754 | 0.932 | 550 | True |
| wavlm-plain-research-s61 | 0.1448 | 0.3533 | 0.2734 | 0.7461 | - | 0.6738 | 0.4962 | - | 0.431 | 0.4894 | 1.571 | 550 | False |
| wavlm-balanced-research-s61 | 0.142 | 0.5083 | 0.1312 | 0.7461 | - | 0.6787 | 0.4962 | - | 0.4098 | 0.482 | 1.441 | 550 | False |
| wavlm-dann-research-s61 | 0.1343 | 0.3351 | 0.1349 | 0.7461 | - | 0.6773 | 0.4962 | - | 0.4523 | 0.4857 | 0.8 | 550 | False |
| wavlm-groupdro-research-s61 | 0.1151 | 0.2603 | 0.1367 | 0.7461 | - | 0.6838 | 0.4962 | - | 0.4411 | 0.4873 | 0.919 | 550 | False |
| wavlm-proj_dann-commercial-s61 | 0.1889 | 0.9219 | 0.1597 | 0.7461 | 0.7227 | 0.6377 | 0.4962 | 0.4757 | 0.3909 | 0.479 | 0.939 | 550 | True |
| wavlm-matched-commercial-s61 | 0.1994 | 0.975 | 0.0898 | 0.7461 | - | 0.6583 | 0.4962 | - | 0.3972 | 0.4775 | 0.874 | 550 | True |
| wavlm-matched_plus-commercial-s61 | 0.1448 | 0.7812 | 0.082 | 0.7461 | - | 0.6403 | 0.4962 | - | 0.3831 | 0.4753 | 1.456 | 550 | True |
| wavlm-matched_proj_dann-commercial-s61 | 0.1455 | 0.8281 | 0.0898 | 0.7461 | 0.714 | 0.6378 | 0.4962 | 0.4679 | 0.3768 | 0.4766 | 1.436 | 550 | True |
| hubert-matched-commercial-s61 | 0.2621 | 1.0 | 0.0508 | 0.7427 | - | 0.6056 | 0.4937 | - | 0.3159 | 0.4725 | 1.144 | 180 | True |
| hubert-matched_plus-commercial-s61 | 0.2786 | 0.9833 | 0.1423 | 0.7427 | - | 0.6728 | 0.4937 | - | 0.4073 | 0.4896 | 1.276 | 180 | True |
| hubert-matched_proj_dann-commercial-s61 | 0.2223 | 0.7 | 0.1328 | 0.7427 | 0.6194 | 0.2762 | 0.4937 | 0.3269 | 0.1127 | 0.2887 | 1.887 | 180 | False |
| hubert-proj_dann-commercial-s61 | 0.2612 | 0.732 | 0.2031 | 0.7427 | 0.6645 | 0.3768 | 0.4937 | 0.3772 | 0.2161 | 0.3792 | 1.252 | 180 | False |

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
- **wavlm-plain-commercial-s61**: worst-corpus rejection 0.29 > 0.2
- **wavlm-plain-research-s61**: worst-corpus rejection 0.27 > 0.2; spoof separability depends on corpus (EER 0.15->0.23 after corpus nulling vs 0.14 after random nulling)
- **hubert-matched_proj_dann-commercial-s61**: spoof separability depends on corpus (EER 0.22->0.42 after corpus nulling vs 0.22 after random nulling)
- **hubert-proj_dann-commercial-s61**: worst-corpus rejection 0.20 > 0.2
