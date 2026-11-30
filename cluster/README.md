# Running evaluations on the AQUA cluster (CPU only)

Compute nodes have **no internet** and run RHEL 7 (glibc 2.17); the login node has internet but
must not run heavy work. Everything lives in `~/scratch` (the home quota is nearly full).

| Step | Where | What |
|---|---|---|
| 1 | laptop | upload code: `git ls-files \| tar czf - -T - \| ssh -p 40826 <user>@aqua.iitm.ac.in 'mkdir -p ~/scratch/lcf/Live-Captions-Free && cd $_ && tar xzf -'` |
| 2 | login node | `bash cluster/fetch_login.sh` — Python wheels, static ffmpeg, models (small, fast from HF) |
| 3 | laptop | download big files (AMI meetings) locally, `rsync -a -e "ssh -p 40826" ... :scratch/lcf_data/`, check `md5sum` on both sides, **then delete the local copies** |
| 4 | CPU job | `qsub -q small20 cluster/job_setup.cmd` — builds `~/scratch/lcf_env` offline, runs tests + speed check |
| 5 | CPU jobs | `qsub -q small20 -v MEETINGS=IS1009a+IS1009b cluster/job_eval.cmd` (`+`, not commas) |
| 6 | login node | `python cluster/aggregate.py ~/scratch/lcf_runs` (light) |

Why CPU only: sherpa-onnx's GPU build needs glibc ≥ 2.34, and GPU nodes are reserved for other work.
`onnxruntime==1.16.3` is the newest CPU wheel built for glibc 2.17; sherpa-onnx bundles its own runtime.
