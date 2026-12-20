#!/bin/bash
# Fetch model cards missing from the shared Hugging Face cache, plus dots.mocr's prompt file,
# so each OCR model runs with its documented prompt. Model weights are already cached.
#SBATCH -J ink_fetch
#SBATCH -p datamover
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH -t 0:30:00
#SBATCH -o /work/users/n/c/ncaren/inkbench/logs/%x_%j.out
W=/work/users/n/c/ncaren
export HF_HOME=$W/hf_cache PYTHONNOUSERSITE=1
module purge; module load anaconda/2024.02; eval "$(conda shell.bash hook)"
conda activate $W/envs/inkbench-ocr
mkdir -p $W/inkbench/cards
python - <<'PY' || exit 1
from huggingface_hub import hf_hub_download
import shutil
models = ["datalab-to/chandra-ocr-2", "rednote-hilab/dots.mocr", "ATH-MaaS/OvisOCR3",
          "PaddlePaddle/PaddleOCR-VL-1.8", "allenai/olmOCR-2-7B-1025", "lightonai/LightOnOCR-3-4B",
          "Qwen/Qwen4-35B-A3B-FP8"]
for m in models:
    try:
        p = hf_hub_download(m, "README.md")
        shutil.copy(p, f"/work/users/n/c/ncaren/inkbench/cards/{m.replace('/', '--')}.md")
        print("ok", m)
    except Exception as e:
        print("FAILED", m, e)
PY
curl -fsSL -o $W/inkbench/cards/dots_mocr_prompts.py \
  https://raw.githubusercontent.com/rednote-hilab/dots.mocr/master/dots_mocr/utils/prompts.py
exit $?
