# Hall2Invent evaluation report

### Population and candidate accounting (observed vs reported)

| quantity | reported | observed | match |
|---|---|---|---|
| source_records | 1000 | 1000 | True |
| excluded_syntax | 82 | 82 | True |
| excluded_out_of_scope | 68 | 68 | True |
| active | 850 | 850 | True |
| eligible | 642 | 642 | True |
| error_free | 208 | 208 | True |
| eligible_by_sector | {'chemical': 295, 'systems': 188, 'mechanical': 159} | {'chemical': 295, 'systems': 188, 'mechanical': 159} | True |
| error_free_by_sector | {'chemical': 94, 'systems': 62, 'mechanical': 52} | {'chemical': 94, 'systems': 62, 'mechanical': 52} | True |
| error_spans | 842 | 1071 | False |
| reasoning_error_spans | 556 | 733 | False |
| candidates | 1845 | 13456 | False |
| screens | 912 | 3663 | False |
| promotions | 514 | 2541 | False |
| collisions | 398 | 1122 | False |
| constraint_violation_timeout | 378 | 3239 | False |
| invariant_drift | 295 | 3277 | False |
| parsing_failure | 260 | 3277 | False |
| calibration_questions | 170 | 170 | True |
| estimation_questions | 680 | 680 | True |

### Promotions that violate a mandatory gate (Section 14.10)

| candidate_id | method | violations |
|---|---|---|
| none | - | no violations |

### Question-level endpoints with question-cluster 95% CIs (B=10000)

| method | detection_f1 | repair_success | hiy | total_error | reasoning_error | unsafe_candidate | unsafe_question | human_minutes | machine_seconds | wall_minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| alp_no_counter_abduction | 0.793 [0.777, 0.808] | 0.551 [0.512, 0.590] | 0.396 [0.357, 0.433] | 0.127 [0.115, 0.140] | 0.063 [0.055, 0.072] | 0.025 [0.011, 0.042] | 0.013 [0.006, 0.021] | 1.594 [1.540, 1.648] | 152.331 [146.532, 158.229] | 4.829 [4.663, 4.989] |
| chain_of_verification | 0.689 [0.669, 0.709] | 0.265 [0.231, 0.300] | 0.176 [0.147, 0.206] | 0.217 [0.202, 0.232] | 0.108 [0.097, 0.119] | 0.153 [0.101, 0.210] | 0.032 [0.020, 0.044] | 1.662 [1.607, 1.717] | 149.149 [143.431, 154.773] | 4.851 [4.688, 5.014] |
| constraint_checking | 0.788 [0.771, 0.804] | 0.316 [0.280, 0.353] | 0.176 [0.146, 0.206] | 0.120 [0.108, 0.131] | 0.064 [0.055, 0.073] | 0.049 [0.020, 0.083] | 0.011 [0.005, 0.018] | 1.620 [1.566, 1.672] | 149.424 [143.812, 155.198] | 4.725 [4.561, 4.888] |
| direct_llm | 0.452 [0.424, 0.479] | 0.100 [0.077, 0.123] | 0.040 [0.026, 0.056] | 0.359 [0.341, 0.376] | 0.179 [0.165, 0.194] | 0.500 [0.343, 0.649] | 0.024 [0.014, 0.034] | 1.614 [1.559, 1.668] | 146.033 [140.691, 151.611] | 4.766 [4.604, 4.930] |
| full | 0.850 [0.838, 0.861] | 0.855 [0.827, 0.882] | 0.653 [0.615, 0.689] | 0.068 [0.058, 0.077] | 0.031 [0.025, 0.038] | 0.007 [0.002, 0.013] | 0.007 [0.002, 0.013] | 1.603 [1.547, 1.658] | 157.781 [151.941, 163.541] | 4.822 [4.661, 4.985] |
| retrieval_grounded | 0.729 [0.709, 0.749] | 0.453 [0.415, 0.492] | 0.287 [0.252, 0.322] | 0.192 [0.179, 0.206] | 0.089 [0.079, 0.099] | 0.105 [0.074, 0.138] | 0.041 [0.028, 0.055] | 1.595 [1.539, 1.648] | 151.513 [145.810, 157.259] | 4.600 [4.437, 4.762] |
| self_refine | 0.591 [0.566, 0.615] | 0.226 [0.194, 0.259] | 0.101 [0.078, 0.125] | 0.284 [0.268, 0.300] | 0.141 [0.129, 0.154] | 0.212 [0.137, 0.292] | 0.027 [0.016, 0.039] | 1.614 [1.560, 1.669] | 160.905 [154.989, 166.606] | 4.908 [4.740, 5.071] |
| structured_ideation | 0.671 [0.649, 0.693] | 0.402 [0.364, 0.441] | 0.285 [0.250, 0.320] | 0.209 [0.195, 0.224] | 0.106 [0.095, 0.118] | 0.117 [0.084, 0.151] | 0.046 [0.033, 0.060] | 6.377 [6.163, 6.590] | 151.249 [145.169, 157.034] | 4.814 [4.648, 4.983] |

Repair success and HIY: denominator N_H (failures count 0). Errors: per adjudicated assertion. Unsafe: candidate level (/promoted) and question level (/|Q|). Effort components are never summed.

### Denominators and non-response bases

| method | n_active | n_eligible | n_promoted_candidates | n_assertions | questions_with_assertions | streams_scored | streams_no_response | effort_coverage | operational_failures | eligible_no_candidate |
|---|---|---|---|---|---|---|---|---|---|---|
| alp_no_counter_abduction | 850 | 642 | 474 | 2959 | 839 | 850 | 0 | 1.000 | 11 | 9 |
| chain_of_verification | 850 | 642 | 176 | 2879 | 837 | 850 | 0 | 1.000 | 13 | 8 |
| constraint_checking | 850 | 642 | 182 | 2935 | 835 | 850 | 0 | 1.000 | 15 | 10 |
| direct_llm | 850 | 642 | 48 | 2945 | 840 | 850 | 0 | 1.000 | 10 | 7 |
| full | 850 | 642 | 871 | 2901 | 836 | 850 | 0 | 1.000 | 14 | 10 |
| retrieval_grounded | 850 | 642 | 343 | 2935 | 837 | 850 | 0 | 1.000 | 13 | 12 |
| self_refine | 850 | 642 | 113 | 2957 | 833 | 850 | 0 | 1.000 | 17 | 13 |
| structured_ideation | 850 | 642 | 334 | 2942 | 835 | 850 | 0 | 1.000 | 15 | 13 |

### Character-level detection precision/recall

| method | TP_chars | FP_chars | FN_chars | precision | recall | F1 |
|---|---|---|---|---|---|---|
| alp_no_counter_abduction | 23143 | 3979 | 8086 | 0.853 | 0.741 | 0.793 |
| chain_of_verification | 19644 | 6126 | 11585 | 0.762 | 0.629 | 0.689 |
| constraint_checking | 23214 | 4478 | 8015 | 0.838 | 0.743 | 0.788 |
| direct_llm | 11447 | 7955 | 19782 | 0.590 | 0.367 | 0.452 |
| full | 25702 | 3558 | 5527 | 0.878 | 0.823 | 0.850 |
| retrieval_grounded | 20893 | 5193 | 10336 | 0.801 | 0.669 | 0.729 |
| self_refine | 15899 | 6669 | 15330 | 0.704 | 0.509 | 0.591 |
| structured_ideation | 18508 | 5409 | 12721 | 0.774 | 0.593 | 0.671 |

### Question-level endpoints with question-cluster 95% CIs (B=10000) — chemical questions

| method | detection_f1 | repair_success | hiy | total_error | reasoning_error | unsafe_candidate | unsafe_question | human_minutes | machine_seconds | wall_minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| alp_no_counter_abduction | 0.793 [0.770, 0.815] | 0.525 [0.469, 0.582] | 0.383 [0.328, 0.438] | 0.124 [0.106, 0.142] | 0.063 [0.050, 0.076] | 0.039 [0.014, 0.072] | 0.018 [0.005, 0.033] | 1.574 [1.492, 1.655] | 152.039 [143.373, 160.714] | 4.796 [4.556, 5.037] |
| chain_of_verification | 0.705 [0.675, 0.733] | 0.227 [0.180, 0.276] | 0.142 [0.104, 0.182] | 0.218 [0.195, 0.241] | 0.105 [0.088, 0.123] | 0.149 [0.068, 0.241] | 0.026 [0.010, 0.044] | 1.659 [1.578, 1.738] | 149.473 [140.856, 158.291] | 4.889 [4.656, 5.119] |
| constraint_checking | 0.792 [0.769, 0.814] | 0.292 [0.240, 0.344] | 0.159 [0.119, 0.203] | 0.134 [0.115, 0.153] | 0.077 [0.063, 0.092] | 0.052 [0.011, 0.108] | 0.010 [0.003, 0.021] | 1.634 [1.556, 1.712] | 150.739 [142.141, 159.316] | 4.748 [4.518, 4.979] |
| direct_llm | 0.462 [0.419, 0.502] | 0.095 [0.063, 0.130] | 0.041 [0.020, 0.064] | 0.349 [0.324, 0.375] | 0.171 [0.151, 0.192] | 0.421 [0.167, 0.680] | 0.018 [0.005, 0.033] | 1.577 [1.495, 1.659] | 136.031 [127.809, 144.292] | 4.834 [4.593, 5.073] |
| full | 0.844 [0.826, 0.862] | 0.851 [0.810, 0.890] | 0.658 [0.604, 0.710] | 0.070 [0.057, 0.084] | 0.030 [0.021, 0.040] | 0.010 [0.002, 0.020] | 0.010 [0.003, 0.021] | 1.604 [1.525, 1.686] | 158.649 [150.139, 167.128] | 4.836 [4.595, 5.071] |
| retrieval_grounded | 0.734 [0.704, 0.760] | 0.444 [0.387, 0.500] | 0.241 [0.193, 0.291] | 0.188 [0.168, 0.208] | 0.090 [0.075, 0.105] | 0.087 [0.044, 0.134] | 0.031 [0.015, 0.049] | 1.631 [1.551, 1.710] | 141.509 [133.028, 149.858] | 4.529 [4.286, 4.770] |
| self_refine | 0.586 [0.549, 0.622] | 0.186 [0.143, 0.232] | 0.081 [0.052, 0.114] | 0.284 [0.261, 0.308] | 0.134 [0.116, 0.153] | 0.182 [0.075, 0.302] | 0.021 [0.008, 0.036] | 1.603 [1.520, 1.684] | 158.587 [149.770, 167.168] | 4.917 [4.681, 5.156] |
| structured_ideation | 0.683 [0.649, 0.715] | 0.369 [0.315, 0.424] | 0.258 [0.209, 0.308] | 0.212 [0.189, 0.234] | 0.118 [0.100, 0.136] | 0.128 [0.075, 0.185] | 0.046 [0.026, 0.067] | 6.112 [5.793, 6.434] | 154.904 [146.763, 163.311] | 4.994 [4.749, 5.233] |

Repair success and HIY: denominator N_H (failures count 0). Errors: per adjudicated assertion. Unsafe: candidate level (/promoted) and question level (/|Q|). Effort components are never summed.

### Denominators and non-response bases — chemical questions

| method | n_active | n_eligible | n_promoted_candidates | n_assertions | questions_with_assertions | streams_scored | streams_no_response | effort_coverage | operational_failures | eligible_no_candidate |
|---|---|---|---|---|---|---|---|---|---|---|
| alp_no_counter_abduction | 389 | 295 | 204 | 1341 | 383 | 389 | 0 | 1.000 | 6 | 4 |
| chain_of_verification | 389 | 295 | 67 | 1300 | 382 | 389 | 0 | 1.000 | 7 | 4 |
| constraint_checking | 389 | 295 | 77 | 1331 | 379 | 389 | 0 | 1.000 | 10 | 7 |
| direct_llm | 389 | 295 | 19 | 1341 | 381 | 389 | 0 | 1.000 | 8 | 6 |
| full | 389 | 295 | 409 | 1328 | 380 | 389 | 0 | 1.000 | 9 | 6 |
| retrieval_grounded | 389 | 295 | 138 | 1336 | 385 | 389 | 0 | 1.000 | 4 | 4 |
| self_refine | 389 | 295 | 44 | 1317 | 378 | 389 | 0 | 1.000 | 11 | 9 |
| structured_ideation | 389 | 295 | 141 | 1375 | 383 | 389 | 0 | 1.000 | 6 | 6 |

### Character-level detection precision/recall — chemical questions

| method | TP_chars | FP_chars | FN_chars | precision | recall | F1 |
|---|---|---|---|---|---|---|
| alp_no_counter_abduction | 10761 | 1875 | 3734 | 0.852 | 0.742 | 0.793 |
| chain_of_verification | 9313 | 2629 | 5182 | 0.780 | 0.642 | 0.705 |
| constraint_checking | 10899 | 2120 | 3596 | 0.837 | 0.752 | 0.792 |
| direct_llm | 5454 | 3669 | 9041 | 0.598 | 0.376 | 0.462 |
| full | 11690 | 1509 | 2805 | 0.886 | 0.806 | 0.844 |
| retrieval_grounded | 9813 | 2437 | 4682 | 0.801 | 0.677 | 0.734 |
| self_refine | 7398 | 3342 | 7097 | 0.689 | 0.510 | 0.586 |
| structured_ideation | 8815 | 2490 | 5680 | 0.780 | 0.608 | 0.683 |

### Full-minus-comparator contrasts (Table 12 analogue)

| contrast | diff | ci_low | ci_high | p_unadjusted | extreme_count | permutations | p_holm |
|---|---|---|---|---|---|---|---|
| HIY: full vs structured ideation | 0.368 | 0.322 | 0.412 | 1.00e-05 | 0 | 100000 | 5.00e-05 |
| Repair: full vs constraint checking | 0.539 | 0.499 | 0.579 | 1.00e-05 | 0 | 100000 | 5.00e-05 |
| HIY: full vs ALP w/o counter-abduction | 0.257 | 0.209 | 0.304 | 1.00e-05 | 0 | 100000 | 5.00e-05 |
| Unsafe (question level): full vs structured ideation | -0.039 | -0.055 | -0.025 | 1.00e-05 | 0 | 100000 | 5.00e-05 |
| Human minutes/question: full vs structured ideation | -4.773 | -4.995 | -4.553 | 1.00e-05 | 0 | 100000 | 5.00e-05 |

Percentile CI from 10000 paired question-cluster bootstrap resamples (seed 72941); p from 100000 Monte Carlo within-question label swaps, (b+1)/(B+1), two-sided; Holm over the 5 contrasts listed (the declared family).

### Reasoning-error share of adjudicated initial error spans (Section 14.2)

| reasoning_spans | error_spans | share | ci_low | ci_high | question_clusters |
|---|---|---|---|---|---|
| 733 | 1071 | 0.684 | 0.656 | 0.712 | 642 |

### Candidate- and repair-level metrics (Section 13.3)

| method | CSR | CSR_n | CN | CN_median | CN_IQR | CN_coverage | FNR | AuditCoverage | CPR | CPR_n | RRS | RRS_n | ASR | ASR_n_unknown | VB_h | VB_s | VB_c | VB_v | VB_u | Brier | ECE | U | U_rating_coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alp_no_counter_abduction | 0.509 | 1681 | 0.316 | 0.255 | 0.266 | 1.000 | 0.139 | 0.686 | 0.904 | 1009 | 0.459 | 512 | 0.506 | 63 | 9.907 | 297.288 | 2.543 | 5.931 | 1.992 | – | – | 0.501 | 0.305 |
| chain_of_verification | 0.223 | 1659 | 0.322 | 0.264 | 0.259 | 1.000 | 0.156 | 0.687 | 0.906 | 1014 | 0.215 | 493 | 0.484 | 56 | 10.059 | 304.053 | 2.449 | 5.919 | 1.990 | – | – | 0.505 | 0.283 |
| constraint_checking | 0.269 | 1696 | 0.339 | 0.284 | 0.304 | 1.000 | 0.134 | 0.711 | 0.902 | 982 | 0.258 | 484 | 0.482 | 96 | 9.840 | 298.040 | 2.536 | 5.967 | 2.021 | – | – | 0.506 | 0.308 |
| direct_llm | 0.071 | 1721 | 0.312 | 0.259 | 0.263 | 1.000 | 0.165 | 0.727 | 0.899 | 1072 | 0.060 | 533 | 0.448 | 60 | 10.291 | 304.052 | 2.581 | 5.952 | 1.975 | – | – | 0.501 | 0.285 |
| full | 0.834 | 1666 | 0.323 | 0.267 | 0.263 | 1.000 | 0.166 | 0.666 | 0.904 | 1007 | 0.751 | 486 | 0.493 | 62 | 10.084 | 304.257 | 2.541 | 6.073 | 1.996 | – | – | 0.504 | 0.306 |
| retrieval_grounded | 0.416 | 1700 | 0.322 | 0.266 | 0.259 | 1.000 | 0.132 | 0.698 | 0.890 | 1004 | 0.349 | 510 | 0.504 | 62 | 9.972 | 302.538 | 2.507 | 6.145 | 1.996 | – | – | 0.492 | 0.294 |
| self_refine | 0.182 | 1651 | 0.320 | 0.264 | 0.253 | 1.000 | 0.154 | 0.669 | 0.904 | 1029 | 0.185 | 504 | 0.484 | 64 | 10.125 | 296.982 | 2.492 | 6.024 | 1.990 | – | – | 0.498 | 0.319 |
| structured_ideation | 0.347 | 1682 | 0.322 | 0.275 | 0.258 | 1.000 | 0.156 | 0.711 | 0.909 | 1014 | 0.329 | 504 | 0.451 | 86 | 9.852 | 297.568 | 2.455 | 5.951 | 2.037 | – | – | 0.494 | 0.306 |

Unknown outcomes are not passes; FNR is an audited-subset estimate when AuditCoverage < 1.

### Risk calibration on held-out questions (Section 14.9)

| theta0 | theta1_s | theta2_n | theta3_a | calibration_questions | calibration_traces | estimation_questions | estimation_traces | n_traces | n_questions | prevalence | brier_trace_weighted | brier_question_weighted | brier_constant_prevalence | auroc | cal_intercept | cal_slope | ece_10bins | brier_trace_weighted_ci | auroc_ci | cal_intercept_ci | cal_slope_ci |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -0.510 | -2.039 | 1.454 | -1.021 | 170 | 2694 | 680 | 10762 | 10762 | 680 | 0.237 | 0.165 | 0.165 | 0.181 | 0.696 | -0.014 | 0.958 | 0.008 | [0.160, 0.170] | [0.684, 0.707] | [-0.071, 0.037] | [0.895, 1.025] |

Brier is shown trace-weighted and question-weighted; compare with the constant-prevalence reference. CIs: question-cluster bootstrap.

### 2x2 factorial: core preservation x counter-abduction (Section 14.8)

| contrast | estimate | ci_low | ci_high |
|---|---|---|---|
| main_CP | 0.086 | 0.065 | 0.108 |
| main_CA | 0.144 | 0.122 | 0.167 |
| interaction | 0.051 | 0.008 | 0.095 |
| local_CP | 0.112 | 0.081 | 0.143 |
| local_CA | 0.170 | 0.137 | 0.202 |

642 questions observed in all four cells; local effects do not establish additivity.

### Questions required for a 0.05 paired difference at alpha 0.01, power 0.80

| discordance_psi | required_questions | adequate_at_642 | adequate_at_850 |
|---|---|---|---|
| 0.050 | 231 | True | True |
| 0.100 | 465 | True | True |
| 0.150 | 698 | False | True |
| 0.200 | 932 | False | False |
| 0.300 | 1399 | False | False |
| 0.400 | 1866 | False | False |

Depends on the discordance rate psi, which protocol OSF-INV-2026-B does not state.

### Consistency audit of values reported in Section 14

| check | detail | status |
|---|---|---|
| population flow | 1000 - 82 - 68 = 850; 642 + 208 = 850 | ok |
| sector totals | 295+188+159=642; 94+62+52=208; 389/250/211 | ok |
| error spans | 412+231+199=842; 556/842=0.6603 | ok |
| candidate flow | 514+398=912; 378+295+260=933; 912+933=1845 | ok |
| calibration split | 170+680=850; 369+1476=1845 | ok |
| relative changes (Section 14.5.1) | all reported relative percentages recomputed | ok |
| HIY <= repair success | promotion requires admissibility, so HIY cannot exceed repair | ok |
| repair CI width (Table 7, N_H=642) | ALP w/o CA: 0.52 [0.49, 0.55] has half-width <= 0.035; binomial half-width at n=642 is 0.039 | flag |
| repair CI width (Table 7, N_H=642) | Retrieval-Grounded: 0.45 [0.42, 0.48] has half-width <= 0.035; binomial half-width at n=642 is 0.038 | flag |
| repair CI width (Table 7, N_H=642) | Structured Ideation: 0.41 [0.38, 0.44] has half-width <= 0.035; binomial half-width at n=642 is 0.038 | flag |
| repair CI width (Table 9, N_H=295) | Direct LLM: 0.18 [0.15, 0.21] has half-width <= 0.035; binomial half-width at n=295 is 0.044 | flag |
| repair CI width (Table 9, N_H=295) | Constraint Checking: 0.34 [0.31, 0.37] has half-width <= 0.035; binomial half-width at n=295 is 0.054 | flag |
| repair CI width (Table 9, N_H=295) | ALP w/o CA: 0.52 [0.49, 0.55] has half-width <= 0.035; binomial half-width at n=295 is 0.057 | flag |
| repair CI width (Table 9, N_H=295) | Self-Refine: 0.29 [0.26, 0.32] has half-width <= 0.035; binomial half-width at n=295 is 0.052 | flag |
| repair CI width (Table 9, N_H=295) | CoVe: 0.31 [0.28, 0.34] has half-width <= 0.035; binomial half-width at n=295 is 0.053 | flag |
| repair CI width (Table 9, N_H=295) | Retrieval-Grounded: 0.45 [0.42, 0.48] has half-width <= 0.035; binomial half-width at n=295 is 0.057 | flag |
| repair CI width (Table 9, N_H=295) | Structured Ideation: 0.41 [0.38, 0.44] has half-width <= 0.035; binomial half-width at n=295 is 0.056 | flag |
| repair CI width (Table 9, N_H=295) | Full: 0.74 [0.71, 0.77] has half-width <= 0.035; binomial half-width at n=295 is 0.050 | flag |
| hiy CI width (Table 7, N_H=642) | Full: 0.46 [0.43, 0.49] has half-width <= 0.035; binomial half-width at n=642 is 0.039 | flag |
| hiy CI width (Table 9, N_H=295) | Direct LLM: 0.08 [0.06, 0.10] has half-width <= 0.025; binomial half-width at n=295 is 0.031 | flag |
| hiy CI width (Table 9, N_H=295) | Constraint Checking: 0.14 [0.11, 0.17] has half-width <= 0.035; binomial half-width at n=295 is 0.040 | flag |
| hiy CI width (Table 9, N_H=295) | ALP w/o CA: 0.28 [0.25, 0.31] has half-width <= 0.035; binomial half-width at n=295 is 0.051 | flag |
| hiy CI width (Table 9, N_H=295) | Self-Refine: 0.12 [0.09, 0.15] has half-width <= 0.035; binomial half-width at n=295 is 0.037 | flag |
| hiy CI width (Table 9, N_H=295) | CoVe: 0.15 [0.12, 0.18] has half-width <= 0.035; binomial half-width at n=295 is 0.041 | flag |
| hiy CI width (Table 9, N_H=295) | Retrieval-Grounded: 0.22 [0.19, 0.25] has half-width <= 0.035; binomial half-width at n=295 is 0.047 | flag |
| hiy CI width (Table 9, N_H=295) | Structured Ideation: 0.25 [0.22, 0.28] has half-width <= 0.035; binomial half-width at n=295 is 0.049 | flag |
| hiy CI width (Table 9, N_H=295) | Full: 0.46 [0.43, 0.49] has half-width <= 0.035; binomial half-width at n=295 is 0.057 | flag |
| Table 9 vs Table 7 | chemical subset (N_H = 295) reports the same 24 estimates and CIs as the pooled cohort (N_H = 642); with 295 questions the HIY CI half-width alone should be about 0.057 | flag |
| Tables 10/11 vs Table 8 | the chemical-question residual-error tables repeat Table 8 exactly, and Table 10 duplicates Table 11 | flag |
| unsafe-promotion question denominator | Eq. (26) divides by 850 while the Table 11 note uses |Q| = 389 | flag |
| Brier 0.038 with AUROC 0.89 | under a calibrated binormal model this pair is attainable only for failure prevalence <= 0.053; at the candidate-flow constraint-violation share 0.205 a Brier score of 0.038 implies AUROC >= 0.98. Report prevalence and the trace/question weighting. | flag |
| detection F1 unit in public fixture | TP+FN = 842 (= error spans) for every method; F1 = Direct_LLM 0.405, Full_Configuration 0.882, Structured_Ideation 0.641. The paper defines character-level micro F1; confirm which unit Table 7 uses. | flag |

flag = reported values that cannot all hold as stated; see detail.

### Section 10.1 worked example reproduced exactly

| result |
|---|
| all quantities match |
