Functions: 150. Verified = compiles under the gate and matches C++ on all 100 held-out inputs.

| Arm | Verified | 95% CI | Compiles | Passes the 10 dataset tests | ...of which diverge on held-out inputs | LLM calls |
|---|---|---|---|---|---|---|
| oneshot | 65/150 (43.3%) | 35.7%-51.3% | 97/150 | 65/150 | 1/65 (1.5%) | 150 |
| context | 76/150 (50.7%) | 42.7%-58.6% | 101/150 | 77/150 | 1/77 (1.3%) | 150 |
| compile_repair | 89/150 (59.3%) | 51.3%-66.9% | 122/150 | 91/150 | 2/91 (2.2%) | 262 |
| difftest_repair | 91/150 (60.7%) | 52.7%-68.1% | 117/150 | 93/150 | 2/93 (2.2%) | 342 |

| Comparison | Difference in verified share | Paired bootstrap 95% CI | Gained | Lost | Exact McNemar p |
|---|---|---|---|---|---|
| oneshot -> context | +7.3 pts | +1.3 to +13.3 | 17 | 6 | 0.0347 |
| context -> compile_repair | +8.7 pts | +4.7 to +13.3 | 13 | 0 | 0.000244 |
| compile_repair -> difftest_repair | +1.3 pts | +0.0 to +3.3 | 2 | 0 | 0.5 |
| oneshot -> difftest_repair | +17.3 pts | +10.7 to +24.0 | 29 | 3 | 2.56e-06 |
