#!/bin/bash
# Qwen4-35B-A3B-FP8 over the InkBench pages, using the vLLM Qwen4 container from census-gold
# (vllm/vllm-openai:qwen4, vLLM >= 0.36) on an RTX PRO 6000. The inkbench-ocr conda env's vLLM 0.31
# can't load qwen4_moe; partition, QoS and node exclusions follow census-gold/slurm/transcribe_rtx.sl.
#   sbatch run_model_qwen4.sl
#   sbatch -t 0:30:00 --export=ALL,EXTRA="--limit 8 --time-budget-min 20" run_model_qwen4.sl   # smoke test
# Limits nest: in-script time budget (150 min) < shell timeout (165 min) < SLURM -t (3 h).
#SBATCH -J ink_qwen4
#SBATCH --partition=rtx6k_gpu
#SBATCH --qos=gpu_rtx6k
#SBATCH --gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1
#SBATCH --exclude=g130901,g171201   # bad GPUs (census-gold notes)
#SBATCH --cpus-per-task=4
#SBATCH --mem=64g
#SBATCH -t 3:00:00
#SBATCH -o /work/users/n/c/ncaren/inkbench/logs/%x_%j.out
W=/work/users/n/c/ncaren
SIF=$W/census-gold/containers/vllm-qwen4.sif
module purge; module load apptainer/1.5.0
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; hostname
timeout 165m apptainer exec --nv --bind /work \
  --env HF_HOME=$W/hf_cache,HF_HUB_OFFLINE=1,VLLM_ENABLE_V1_MULTIPROCESSING=0,PYTHONNOUSERSITE=1 \
  $SIF python3 $W/inkbench/code/run_vllm_ocr.py qwen4-35b-a3b --root $W/inkbench $EXTRA
rc=$?
exit $rc
