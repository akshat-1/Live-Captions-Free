# G2b runs (in run order)

| run | temp_c_p50 | pcore_mhz_mean | other_cores | battery_wh | step_p50 | step_p95 | step_rtf | guessed | accuracy | label_p95 | lag_p95 | lost | noise_words | skip_words | steps_skipped | staleness_p95_ms | backlog_p95_ms | backlog_max_ms | warnings | max_wait_final_ms | all_pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline-1 | 95.0 | 3984.935 | 0.95 | None | 344.5 | 500.7 | 1.043 | 0.37 | 99.23 | 1.872 | 62.265 | 0 | 0 | 0 | 0 | 1684.856 | 1520.0 | 2580.0 | 0 | 2500 | False |
| adaptive | 96.0 | 3825.056 | 0.63 | None | 343.8 | 493.7 | 1.029 | 0.05 | 99.06 | 1.831 | 61.865 | 0 | 0 | 0 | 0 | 1633.521 | 1494.0 | 1680.0 | 0 | 2064 | False |
| pin-nospin | 91.0 | 3369.389 | 0.27 | None | 303.8 | 437.6 | 0.912 | 0.33 | 99.28 | 1.78 | 58.865 | 0 | 0 | 0 | 0 | 1581.677 | 1460.0 | 2780.0 | 0 | 2500 | False |
| vad-gate | 96.0 | 3193.406 | 0.28 | None | 353.8 | 489.7 | 1.02 | 0.14 | 99.28 | 1.818 | 61.7 | 0 | 0 | 0 | 182 | 1579.594 | 1480.0 | 3560.0 | 0 | 2500 | False |
| all-1 | 96.0 | 2815.175 | 0.26 | None | 343.6 | 497.1 | 1.036 | 0.51 | 99.23 | 1.883 | 60.2 | 0 | 0 | 0 | 182 | 1737.21 | 1540.0 | 3420.0 | 1 | 2091 | False |
| pin-spin | 96.0 | 3505.838 | 0.26 | None | 291.3 | 378.5 | 0.789 | 0.05 | 99.23 | 1.739 | 60.54 | 0 | 0 | 0 | 0 | 1504.308 | 1400.0 | 1520.0 | 0 | 2500 | True |
| pin-other | 96.0 | 3376.646 | 0.27 | None | 352.3 | 493.9 | 1.029 | 0.05 | 99.23 | 1.845 | 64.03 | 0 | 0 | 0 | 0 | 1613.75 | 1500.0 | 1700.0 | 0 | 2500 | False |
| chunk-12 | 81.0 | 2339.608 | 0.27 | None | 374.4 | 644.9 | 0.672 | 0.05 | 99.17 | 2.276 | 58.3 | 0 | 0 | 0 | 87 | 2201.362 | 1940.0 | 2460.0 | 0 | 2653 | True |
| baseline-2 | 96.0 | 3397.326 | 0.26 | None | 349.1 | 487.8 | 1.016 | 0.05 | 99.23 | 1.853 | 61.97 | 0 | 0 | 0 | 0 | 1607.933 | 1480.0 | 1700.0 | 0 | 2500 | False |
| all-2threads | 97.0 | 2598.487 | 0.27 | None | 477.1 | 632.2 | 1.317 | 84.18 | 83.91 | 4.073 | 58.965 | 0 | 0 | 0 | 182 | 13505.964 | 13105.0 | 15900.0 | 3 | 4000 | False |
| all-2 | 96.0 | 2753.496 | 0.26 | None | 350.5 | 584.9 | 1.219 | 16.94 | 95.37 | 4.056 | 59.5 | 0 | 0 | 0 | 182 | 16273.8 | 15240.0 | 29120.0 | 2 | 4000 | False |
| pauses-ungated | 96.0 | 3285.924 | 0.24 | None | 343.1 | 484.9 | 1.01 | 0.22 | 99.04 | 1.83 | 62.095 | 0 |  | 0 | 0 | 1607.678 | 1480.0 | 1640.0 | 0 | 2500 | False |
| pauses-gated | 96.0 | 2998.614 | 0.22 | None | 328.5 | 487.1 | 1.015 | 2.67 | 99.13 | 2.054 | 61.895 | 0 |  | 0 | 90 | 2018.704 | 1820.0 | 4240.0 | 2 | 2500 | False |

## Configurations (pass = every run passes, at least 2 runs; docs/manual/G2b-gate.md)

| configuration | runs | runs passing | verdict |
|---|---|---|---|
| baseline | baseline-1, baseline-2 | 0 | FAIL |
| adaptive | adaptive | 0 | single-run result: fails |
| pin-nospin | pin-nospin | 0 | single-run result: fails |
| vad-gate | vad-gate | 0 | single-run result: fails |
| all | all-1, all-2 | 0 | FAIL |
| pin-spin | pin-spin | 1 | single-run result: all checks pass |
| pin-other | pin-other | 0 | single-run result: fails |
| all[diar.chunk_len=12] | chunk-12 | 1 | single-run result: all checks pass |
| all@2t | all-2threads | 0 | single-run result: fails |
| baseline@pauses | pauses-ungated | 0 | single-run result: fails |
| all@pauses | pauses-gated | 0 | single-run result: fails |
