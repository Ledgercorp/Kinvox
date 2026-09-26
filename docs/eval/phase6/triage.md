# Phase 6 development triage

Development data only (calib-a / dev-eval / train-val). Probe values are balanced-accuracy advantage over chance; dependence_ratio_vs_random = calib-a spoof EER after INLP-nulling the corpus subspace / EER after nulling the same number of random directions (near 1 = the spoof cue does not route through corpus identity; > 1.5 = guard fires).

| run | eer_calib_a | unseen_family_acceptance | worst_corpus_bonafide_rejection | corpus_probe_backbone | corpus_probe_projection | corpus_probe_embedding | corpus_probe_natural_backbone | corpus_probe_natural_projection | corpus_probe_natural_embedding | construction_probe_embedding | dependence_ratio_vs_random | latency_ms_2s_4threads | promotable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whisper-plain-commercial-s61 | 0.2223 | 0.5816 | 0.3008 | 0.747 | - | 0.7061 | - | - | - | 0.4982 | - | 110 | False |
| whisper-balanced-commercial-s61 | 0.2143 | 0.6105 | 0.1836 | 0.747 | - | 0.7079 | - | - | - | 0.4984 | - | 110 | True |
| whisper-groupdro-commercial-s61 | 0.215 | 0.655 | 0.168 | 0.747 | - | 0.6946 | - | - | - | 0.4986 | - | 110 | True |
| whisper-plain-research-s61 | 0.2022 | 0.5826 | 0.2109 | 0.747 | - | 0.7043 | - | - | - | 0.4982 | - | 110 | False |
| whisper-balanced-research-s61 | 0.2047 | 0.5403 | 0.1758 | 0.747 | - | 0.7008 | - | - | - | 0.4982 | - | 110 | False |
| whisper-groupdro-research-s61 | 0.2196 | 0.5754 | 0.1367 | 0.747 | - | 0.7069 | - | - | - | 0.498 | - | 110 | False |
| hubert-plain-commercial-s61 | 0.2823 | 0.718 | 0.3008 | 0.7427 | - | 0.6676 | - | - | - | 0.488 | - | 180 | False |
| hubert-balanced-commercial-s61 | 0.2848 | 0.7748 | 0.2969 | 0.7427 | - | 0.6676 | - | - | - | 0.4848 | - | 180 | False |
| hubert-groupdro-commercial-s61 | 0.3111 | 0.78 | 0.13 | 0.7427 | - | 0.6572 | - | - | - | 0.4864 | - | 180 | True |
| hubert-plain-research-s61 | 0.2534 | 0.689 | 0.2812 | 0.7427 | - | 0.659 | - | - | - | 0.4894 | - | 180 | False |
| hubert-balanced-research-s61 | 0.2438 | 0.6436 | 0.1953 | 0.7427 | - | 0.6491 | - | - | - | 0.4898 | - | 180 | False |
| hubert-groupdro-research-s61 | 0.2484 | 0.6446 | 0.1602 | 0.7427 | - | 0.6442 | - | - | - | 0.4897 | - | 180 | False |
| whisper-dann-commercial-s61 | 0.272 | 0.7128 | 0.3438 | 0.747 | - | 0.6823 | - | - | - | 0.4922 | 1.195 | 110 | False |
| whisper-dann-research-s61 | 0.2134 | 0.6405 | 0.2109 | 0.747 | - | 0.7091 | - | - | - | 0.4952 | 1.009 | 110 | False |
| whisper-proj_dann-commercial-s61 | 0.2491 | 0.6808 | 0.1523 | 0.747 | 0.7326 | 0.6944 | - | - | - | 0.4919 | 1.068 | 110 | True |
| whisper-matched-commercial-s61 | 0.2274 | 0.8222 | 0.043 | 0.747 | - | 0.6949 | - | - | - | 0.496 | 1.198 | 110 | True |
| whisper-matched_plus-commercial-s61 | 0.1855 | 0.4814 | 0.2344 | 0.747 | - | 0.7003 | - | - | - | 0.4936 | 1.814 | 110 | False |
| whisper-matched_proj_dann-commercial-s61 | 0.1734 | 0.5878 | 0.1367 | 0.747 | 0.7351 | 0.6851 | - | - | - | 0.491 | 1.068 | 110 | True |
| hubert-dann-commercial-s61 | 0.3058 | 0.782 | 0.1914 | 0.7427 | - | 0.7001 | - | - | - | 0.4883 | 0.991 | 180 | True |
| hubert-dann-research-s61 | 0.2841 | 0.751 | 0.2148 | 0.7427 | - | 0.6892 | - | - | - | 0.4872 | 1.033 | 180 | False |
| wavlm-plain-commercial-s61 | 0.1638 | 0.3419 | 0.293 | 0.7461 | - | 0.6879 | 0.4962 | - | 0.4452 | 0.4901 | 0.945 | 550 | False |
| wavlm-balanced-commercial-s61 | 0.1873 | 0.376 | 0.1559 | 0.7461 | - | 0.6686 | 0.4962 | - | 0.4341 | 0.4835 | 1.215 | 550 | True |
| wavlm-dann-commercial-s61 | 0.188 | 0.3988 | 0.1535 | 0.7461 | - | 0.6879 | 0.4962 | - | 0.4492 | 0.4882 | 0.828 | 550 | True |
| wavlm-groupdro-commercial-s61 | 0.1569 | 0.3017 | 0.1484 | 0.7461 | - | 0.6029 | 0.4962 | - | 0.3646 | 0.4754 | 0.938 | 550 | True |
| wavlm-plain-research-s61 | 0.1448 | 0.3533 | 0.2734 | 0.7461 | - | 0.6735 | 0.4962 | - | 0.4316 | 0.4894 | 1.618 | 550 | False |
| wavlm-balanced-research-s61 | 0.142 | 0.281 | 0.1312 | 0.7461 | - | 0.6784 | 0.4962 | - | 0.4098 | 0.482 | 1.356 | 550 | False |
| wavlm-dann-research-s61 | 0.1343 | 0.2366 | 0.1349 | 0.7461 | - | 0.677 | 0.4962 | - | 0.4526 | 0.4859 | 0.814 | 550 | False |
| wavlm-groupdro-research-s61 | 0.1151 | 0.2603 | 0.1367 | 0.7461 | - | 0.6838 | 0.4962 | - | 0.4402 | 0.4873 | 0.932 | 550 | False |
| wavlm-proj_dann-commercial-s61 | 0.1889 | 0.4091 | 0.1597 | 0.7461 | 0.7233 | 0.6376 | 0.4962 | 0.4745 | 0.3909 | 0.4788 | 1.045 | 550 | True |
| wavlm-matched-commercial-s61 | 0.1994 | 0.5062 | 0.0898 | 0.7461 | - | 0.6583 | 0.4962 | - | 0.3972 | 0.4772 | 0.875 | 550 | True |
| wavlm-matched_plus-commercial-s61 | 0.1448 | 0.3698 | 0.082 | 0.7461 | - | 0.6397 | 0.4962 | - | 0.3831 | 0.4755 | 1.459 | 550 | True |
| wavlm-matched_proj_dann-commercial-s61 | 0.1455 | 0.3977 | 0.0898 | 0.7461 | 0.7175 | 0.6375 | 0.4962 | 0.4687 | 0.3768 | 0.4763 | 1.335 | 550 | True |

## Not promotable

- **whisper-plain-commercial-s61**: worst-corpus rejection 0.30 > 0.2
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
