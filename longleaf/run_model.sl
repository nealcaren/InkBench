#!/bin/bash
# One local OCR model over the InkBench pages on one L40S.
#   sbatch --export=ALL,MODEL=dots.mocr,EXTRA=--printed-only run_model.sl
#   sbatch -t 0:25:00 --export=ALL,MODEL=dots.mocr,EXTRA="--printed-only --limit 8" run_model.sl   # smoke test
# Limits nest: in-script time budget (150 min) < shell timeout (165 min) < SLURM -t (3 h).
#SBATCH -J ink_ocr
#SBATCH -p l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48g
#SBATCH -t 3:00:00
#SBATCH -o /work/users/n/c/ncaren/inkbench/logs/%x_%j.out
W=/work/users/n/c/ncaren
export HF_HOME=$W/hf_cache HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=$W/vllm_cache TMPDIR=$W/tmp PYTHONNOUSERSITE=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # no nvcc on compute nodes
module purge; module load anaconda/2024.02; eval "$(conda shell.bash hook)"
conda activate $W/envs/inkbench-ocr
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
timeout 165m python $W/inkbench/code/run_vllm_ocr.py "$MODEL" --root $W/inkbench $EXTRA
rc=$?
exit $rc
