Functions: 150. Verified = builds under the gate and matches C++ on every input of all three pools (the dataset's tests, the feedback inputs and the 100 held-out inputs).

| Arm | Verified | 95% CI | Compiles | Passes the dataset tests | ...of which diverge on held-out inputs | LLM calls |
|---|---|---|---|---|---|---|
| oneshot | 64/150 (42.7%) | 35.0%-50.7% | 96/150 | 65/150 | 1/65 (1.5%) | 150 |
| clang_facts | 74/150 (49.3%) | 41.4%-57.3% | 97/150 | 75/150 | 1/75 (1.3%) | 150 |
| context | 76/150 (50.7%) | 42.7%-58.6% | 100/150 | 77/150 | 1/77 (1.3%) | 150 |
| compile_repair | 89/150 (59.3%) | 51.3%-66.9% | 122/150 | 91/150 | 2/91 (2.2%) | 263 |
| difftest_repair | 90/150 (60.0%) | 52.0%-67.5% | 117/150 | 92/150 | 2/92 (2.2%) | 344 |

Steps of the ladder (Holm-adjusted across these three):

| Comparison | Difference in verified share | Newcombe paired 95% CI | Gained | Lost | Exact McNemar p | Holm p |
|---|---|---|---|---|---|---|
| oneshot -> context | +8.0 pts | +1.6 to +14.3 | 18 | 6 | 0.023 | 0.045 |
| context -> compile_repair | +8.7 pts | +4.0 to +13.2 | 13 | 0 | 0.00024 | 0.00073 |
| compile_repair -> difftest_repair | +0.7 pts | -1.2 to +2.6 | 1 | 0 | 1 | 1 |

Other comparisons (unadjusted):

| Comparison | Difference in verified share | Newcombe paired 95% CI | Gained | Lost | Exact McNemar p |
|---|---|---|---|---|---|
| oneshot -> difftest_repair | +17.3 pts | +10.3 to +24.0 | 29 | 3 | 2.6e-06 |
| oneshot -> clang_facts | +6.7 pts | +0.2 to +13.0 | 17 | 7 | 0.064 |
| clang_facts -> context | +1.3 pts | -0.9 to +3.6 | 2 | 0 | 0.5 |

Sensitivity to the definition of verified:

| Verified on | oneshot | clang_facts | context | compile_repair | difftest_repair | oneshot -> difftest_repair (95% CI) |
|---|---|---|---|---|---|---|
| held-out inputs only (100) | 65 | 74 | 76 | 89 | 90 | +16.7 pts (+9.7 to +23.3) |
| dataset tests and held-out inputs (110) | 64 | 74 | 76 | 89 | 90 | +17.3 pts (+10.3 to +24.0) |
| all three pools (140, the study's definition) | 64 | 74 | 76 | 89 | 90 | +17.3 pts (+10.3 to +24.0) |
