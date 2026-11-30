#!/bin/bash
#PBS -N lcf_setup
#PBS -o lcf_setup.log
#PBS -e lcf_setup.err
#PBS -l walltime=02:00:00
#PBS -l select=1:ncpus=8:mem=16gb
set -euo pipefail
bash "$HOME/scratch/lcf/Live-Captions-Free/cluster/setup.sh"
