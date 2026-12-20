#!/bin/bash
# Build the InkBench local-OCR environment: vLLM 0.31 (CUDA 13.0 wheels) plus the official
# olmocr and chandra-ocr packages, installed without dependencies, for their prompt builders.
#SBATCH -J ink_setup
#SBATCH -p general               # package installs: CPU job on general (unc-hpc v2.27.3)
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 1:00:00
#SBATCH -o /work/users/n/c/ncaren/inkbench/logs/%x_%j.out
W=/work/users/n/c/ncaren
ENV=$W/envs/inkbench-ocr
export UV_CACHE_DIR=$W/uv_cache PIP_CACHE_DIR=$W/pip_cache TMPDIR=$W/tmp PYTHONNOUSERSITE=1
mkdir -p $TMPDIR
module purge; module load anaconda/2024.02; eval "$(conda shell.bash hook)"
[ -d $ENV ] || conda create -y -p $ENV python=3.12 || exit 1
conda activate $ENV
pip install -q uv || exit 1
# Setup nodes have no GPU, so pin the CUDA build rather than letting the installer detect it
uv pip install "vllm==0.31.0" --torch-backend cu130 || exit 1
uv pip install --no-deps olmocr chandra-ocr || exit 1
uv pip install pillow pyyaml huggingface_hub || exit 1
python -c "import torch, vllm, transformers; print(torch.__version__, torch.version.cuda, vllm.__version__, transformers.__version__); assert torch.version.cuda"
exit $?
