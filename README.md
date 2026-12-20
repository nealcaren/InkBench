# InkBench

InkBench is a corpus for evaluating how well multimodal LLMs transcribe historical documents: 400 pages from the late 1700s to the early 1900s, with reference transcriptions by Library of Congress volunteers.

This is **InkBench 2.0** (December 20, 2026). It changes the prompt, the scoring and a few references, and reruns current models, so its scores are not comparable with 1.x. See [what changed](#whats-new-in-20) and the [1.x results](docs/inkbench-1.md).

## Leaderboard

All 400 pages. Accuracy is 1 − character error rate, averaged over pages; the 95% confidence interval reflects which pages were sampled. Cost is the standard API price to transcribe 1,000 pages, from each model's measured token use.

| Model | Accuracy (95% CI) | Book | Handwritten | Mixed | Other | Word recall | Word precision | Names & numbers | Failures | Cost per 1K |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Gemini 4 Hydrogen (low effort) | **0.945** (0.932–0.957) | 0.955 | 0.962 | 0.903 | 0.939 | 0.967 | 0.964 | 0.899 | 0.2% | $10.50 |
| Gemini 3.8 Flash | **0.939** (0.927–0.950) | 0.941 | 0.953 | 0.914 | 0.939 | 0.966 | 0.956 | 0.891 | 0.0% | $22.09 |
| Claude Sonnet 5.5 (low effort) | **0.933** (0.919–0.945) | 0.942 | 0.946 | 0.882 | 0.956 | 0.955 | 0.944 | 0.880 | 0.0% | $15.85 |
| Mistral 5 Flash | **0.918** (0.903–0.933) | 0.940 | 0.913 | 0.871 | 0.943 | 0.938 | 0.942 | 0.849 | 0.2% | $2.33 |
| Qwen4-35B-A3B | **0.912** (0.897–0.925) | 0.937 | 0.898 | 0.864 | 0.944 | 0.914 | 0.920 | 0.821 | 0.2% | $0.78 |
| Qwen4-35B-A3B FP8 (local) | **0.910** (0.895–0.924) | 0.928 | 0.901 | 0.862 | 0.954 | 0.915 | 0.916 | 0.825 | 0.2% | local |
| Gemini 3.5 Flash-Lite | **0.906** (0.890–0.921) | 0.925 | 0.918 | 0.837 | 0.935 | 0.934 | 0.926 | 0.848 | 0.0% | $1.49 |
| DeepSeek V4.1 Flash | **0.902** (0.887–0.917) | 0.926 | 0.893 | 0.859 | 0.920 | 0.913 | 0.909 | 0.819 | 0.0% | $6.03 |
| Claude Haiku 5.5 | **0.902** (0.887–0.916) | 0.920 | 0.910 | 0.838 | 0.934 | 0.930 | 0.926 | 0.847 | 0.2% | $1.08 |
| Qwen3.8 Flash | **0.902** (0.884–0.918) | 0.932 | 0.880 | 0.866 | 0.921 | 0.907 | 0.920 | 0.813 | 1.8% | $2.06 |
| Chandra OCR 2 (local) | **0.894** (0.874–0.913) | 0.911 | 0.900 | 0.834 | 0.925 | 0.915 | 0.922 | 0.815 | 1.5% | local |
| Qwen3.5-9B (local) | **0.887** (0.869–0.905) | 0.906 | 0.874 | 0.849 | 0.929 | 0.902 | 0.900 | 0.812 | 1.2% | local |
| Mistral 5 Nano | **0.880** (0.862–0.899) | 0.914 | 0.847 | 0.847 | 0.916 | 0.887 | 0.912 | 0.803 | 1.0% | $1.55 |
| GPT-6 Luna | **0.867** (0.848–0.885) | 0.914 | 0.797 | 0.842 | 0.941 | 0.866 | 0.913 | 0.770 | 0.0% | $1.73 |
| Nemotron 3.5 Super VL | **0.831** (0.807–0.853) | 0.857 | 0.767 | 0.821 | 0.936 | 0.824 | 0.867 | 0.724 | 3.8% | $2.87 |

![Accuracy vs. cost for InkBench 2.0](cost_vs_accuracy_v2.png)

The top three models' confidence intervals overlap, so treat their order as unsettled. Handwriting separates models most (0.77 to 0.96). Mistral 5 Flash and Qwen4-35B-A3B come within about three points of the leaders at a fraction of the cost.

## Printed-only track

The 200 book and other typed/printed pages, for comparing with OCR engines that don't handle handwriting. Every model above is scored on these pages too, alongside open OCR models run locally. Models marked *local* ran on one GPU of UNC's Longleaf cluster, so they have no API cost.

| Model | Accuracy (95% CI) | Book | Other | Word recall | Word precision | Names & numbers | Failures | Cost per 1K |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Gemini 4 Hydrogen (low effort) | **0.952** (0.933–0.968) | 0.955 | 0.939 | 0.980 | 0.972 | 0.923 | 0.0% | $10.50 |
| Claude Sonnet 5.5 (low effort) | **0.945** (0.927–0.961) | 0.942 | 0.956 | 0.973 | 0.957 | 0.913 | 0.0% | $15.85 |
| Gemini 3.8 Flash | **0.941** (0.922–0.958) | 0.941 | 0.939 | 0.979 | 0.967 | 0.921 | 0.0% | $22.09 |
| Mistral 5 Flash | **0.940** (0.921–0.958) | 0.940 | 0.943 | 0.968 | 0.964 | 0.904 | 0.0% | $2.33 |
| Qwen4-35B-A3B | **0.939** (0.921–0.955) | 0.937 | 0.944 | 0.960 | 0.956 | 0.895 | 0.0% | $0.78 |
| Qwen4-35B-A3B FP8 (local) | **0.933** (0.914–0.953) | 0.928 | 0.954 | 0.958 | 0.951 | 0.896 | 0.5% | local |
| Qwen3.8 Flash | **0.929** (0.907–0.949) | 0.932 | 0.921 | 0.950 | 0.950 | 0.891 | 1.0% | $2.06 |
| Gemini 3.5 Flash-Lite | **0.927** (0.906–0.946) | 0.925 | 0.935 | 0.962 | 0.946 | 0.901 | 0.0% | $1.49 |
| DeepSeek V4.1 Flash | **0.925** (0.903–0.944) | 0.926 | 0.920 | 0.950 | 0.941 | 0.885 | 0.0% | $6.03 |
| Claude Haiku 5.5 | **0.923** (0.901–0.942) | 0.920 | 0.934 | 0.966 | 0.952 | 0.907 | 0.0% | $1.08 |
| GPT-6 Luna | **0.919** (0.897–0.940) | 0.914 | 0.941 | 0.937 | 0.954 | 0.873 | 0.0% | $1.73 |
| Chandra OCR 2 (local) | **0.914** (0.885–0.940) | 0.911 | 0.925 | 0.947 | 0.952 | 0.883 | 1.5% | local |
| Mistral 5 Nano | **0.914** (0.891–0.936) | 0.914 | 0.916 | 0.939 | 0.952 | 0.875 | 1.0% | $1.55 |
| Qwen3.5-9B (local) | **0.911** (0.882–0.935) | 0.906 | 0.929 | 0.948 | 0.938 | 0.885 | 2.0% | local |
| LightOnOCR-3-4B (local) | **0.907** (0.883–0.928) | 0.901 | 0.930 | 0.928 | 0.969 | 0.843 | 0.5% | local |
| dots.mocr (local) | **0.897** (0.865–0.925) | 0.897 | 0.900 | 0.916 | 0.946 | 0.842 | 2.0% | local |
| OvisOCR3 (local) | **0.874** (0.837–0.908) | 0.874 | 0.876 | 0.889 | 0.927 | 0.821 | 1.5% | local |
| Nemotron 3.5 Super VL | **0.873** (0.836–0.905) | 0.857 | 0.936 | 0.892 | 0.941 | 0.833 | 5.0% | $2.87 |
| olmOCR-2 (local) | **0.870** (0.840–0.898) | 0.876 | 0.844 | 0.894 | 0.940 | 0.803 | 2.5% | local |
| Tesseract 5.5.5 (local) | **0.753** (0.709–0.794) | 0.740 | 0.805 | 0.756 | 0.784 | 0.680 | 1.5% | local |

None of the open OCR-specialized models beats the general vision models on these pages, although several lead benchmarks of modern documents. Their weak spots here are long historical tables and runaway repetition. Chandra OCR 2 is the strongest of them and is the only one run on all 400 pages, since it also handles handwriting. Qwen4-35B-A3B run locally matches the API version. Qwen3.5-9B, a quarter the size, gives up about two points (0.887 overall), spread across every document type.

## Columns

- **Accuracy:** 1 − CER per page, capped at 0, then averaged with every page weighted equally. Before comparing, text is Unicode-normalized, accents and ligatures are folded (ü → u, æ → ae), markdown, HTML and editorial markup are removed, case and punctuation are dropped, and word spaces are kept.
- **Book / Handwritten / Mixed / Other:** accuracy by document type.
- **Word recall:** share of the reference's words that appear in the output, ignoring order. A rough measure of whether a page could be found by searching for its words.
- **Word precision:** share of the output's words that appear in the reference, ignoring order. Low precision means added or invented text.
- **Names & numbers:** word recall restricted to capitalized words and anything containing a digit. A crude stand-in for names, places, dates and amounts.
- **Failures:** pages with an empty output (a refusal) or a CER above 1, such as runaway repetition.
- **Cost per 1K:** standard (non-batch) list price on OpenRouter or the provider's API, December 2026. Claude Sonnet 5.5 was run through the Anthropic Batches API, which halves the price; it is listed at the standard price like the others.

A refusal counts as a failed page and scores 0. A page whose request never completed (a timeout or connection error) is rerun; a model with any such pages is marked incomplete and left off the leaderboard.

## What's new in 2.0

- **Prompt:** zero-shot. The 1.x prompt included two example images with their transcriptions. On a 100-page test the examples didn't improve accuracy, cost 25–45% more, and some models copied the examples' text instead of transcribing the page. The written guide, adapted from the [LoC transcription guidelines](https://crowd.loc.gov/get-started/how-to-transcribe/), is kept, with instructions for the LoC website removed and an instruction to output plain text added: [scripts/prompt_v2.md](scripts/prompt_v2.md).
- **Scoring:** [evaluate_v2.py](evaluate_v2.py). Per-page CER is capped, refusals count as failures, accents are folded instead of deleted, word spaces count, and scores are always recomputed. It adds word recall, word precision, names & numbers, failure rates, bootstrap confidence intervals and the printed-only track.
- **Corpus:** one page was removed because it duplicated a prompt example, and a randomly drawn replacement keeps the total at 400. Three incomplete or incorrect references were fixed and double-encoded characters were repaired in 21 files. Details in [CORRECTIONS.md](CORRECTIONS.md).
- **Models:** only current, inexpensive models were rerun, plus Gemini 4 Hydrogen and Claude Sonnet 5.5 at low reasoning effort as top-end references. Every other model uses its default settings.
- **Local models:** open OCR models chosen from current OCR leaderboards (olmOCR-Bench, OmniDocBench, the FineBooks historical-books leaderboard), run with vLLM. Each OCR-specialized model gets the prompt and settings from its model card or official package rather than the InkBench prompt; general vision models (Qwen) get the InkBench prompt. Picture descriptions that Chandra adds are dropped, as its own text export does.

## Run your own model

1. Transcribe each image in `benchmark-images/` and save the text as `ocr-results-v2/<your-model>/<image name>.txt` (for example, `mss1187900041-49.jpg` → `mss1187900041-49.txt`). An empty file means the model declined; a missing file means the page wasn't run.
2. Score:
   ```
   INKBENCH_HYPS=ocr-results-v2 INKBENCH_OUT=evaluations/v2 uv run evaluate_v2.py
   ```
   This writes `evaluations/v2/leaderboard.csv`, `leaderboard_printed.csv` and per-page scores. A model run only on the printed pages appears on the printed-only board.

The 2.0 API runs used [scripts/run_one_model.py](scripts/run_one_model.py) (OpenRouter, with `--zero-shot --prompt scripts/prompt_v2.md --out-root ocr-results-v2`) and [scripts/run_anthropic_batch.py](scripts/run_anthropic_batch.py) (Anthropic Batches API). Local OCR models run with vLLM on a GPU cluster using [longleaf/](longleaf/). Costs come from [scripts/costs_v2.py](scripts/costs_v2.py) and the plot from [scripts/plot_v2.py](scripts/plot_v2.py).

## Corpus

The corpus is a random sample of 400 images from nine Library of Congress collections transcribed by volunteers in the [By the People](https://crowd.loc.gov/) project. Creation dates range from the late 1700s to the early 1900s. Images were restricted to single pages with more than 25 words. It has four kinds of documents:
* Book pages (n=160, median of 171 words per page)
* Handwritten pages (n=120, median of 171 words per page)
* Other printed materials (n=40, median of 168 words per page)
* Documents with print and handwriting (n=80, median of 90 words per page)

Volunteers didn't always follow the transcription guidelines exactly, so the references are a good but imperfect target. The confidence intervals cover page sampling only; models also vary from run to run, so small differences between models are within noise.
