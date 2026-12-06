# G2b round 2 — all runs

| run | gate | variant | clip | started | mains | turbo | temp_c_p50 | pcore_mhz | step_p50 | step_p95 | label_p95 | backlog_p95 | backlog_max | backlog_trend | guessed_pct | unknown_pct | accuracy | accuracy_labelled | lost | warnings | warning_latency_s | wrong_names | strangers | wer | package_w | package_j_per_audio_min | battery_wh | recovery_s | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| batt-turbo-off-a1 | battery | default | es2004a | 2026-12-05 14:53:18 | False | False | 75.0 | 1999.087 | 781.4 | 1026.6 | 10.293 | 9920.0 | 10700.0 | 0.471 | 4.679 | 40.009 | 59.28 | 98.9 | 0 | 4 | 19.5 | 1 | 1 | 23.82 | None | None | 15.11 | None | False |
| batt-turbo-off | battery | default | es2004a | 2026-12-05 18:29:46 | False | False | 75.0 | 2092.327 | 617.1 | 813.5 | 10.488 | 9970.0 | 10660.0 | 0.734 | 0.0 | 25.831 | 73.18 | 99.03 | 0 | 4 | 19.5 | 0 | 0 | 23.82 | None | None | 15.66 | None | False |
| batt-turbo-on | battery | default | es2004a | 2026-12-05 18:50:32 | False | True | 76.0 | 2089.409 | 638.0 | 838.3 | 10.43 | 9866.999999999998 | 10560.0 | 1.005 | 0.0 | 28.03 | 70.87 | 99.23 | 0 | 4 | 19.4 | 0 | 0 | 23.82 | None | None | 18.06 | None | False |
| batt-plugin | battery | default | es2004a | 2026-12-05 21:13:25 | False | False | 74.0 | 2985.267 | 446.4 | 812.9 | 9.954 | 9500.0 | 10660.0 | -2.501 | 0.047 | 12.681 | 82.6 | 94.64 | 0 | 2 | 19.4 | 1 | 0 | 23.82 | None | None | 5.41 | 0.0 | False |

| configuration (gate / variant / clip) | runs | passing | verdict |
|---|---|---|---|
| battery / default / es2004a | batt-turbo-off-a1, batt-turbo-off, batt-turbo-on, batt-plugin | 0 | FAIL |
