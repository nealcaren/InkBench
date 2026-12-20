#!/usr/bin/env python3
"""Cost per 1,000 images for the InkBench 2.0 API runs, from observed token usage.

Reads ocr-results-v2/token_usage.csv and writes evaluations/v2/costs.csv. Prices are each
provider's standard (non-batch) list price on OpenRouter or the Anthropic API, in dollars per
million tokens, as of 2026-12-20. Claude Sonnet 5.5 was run through the Anthropic Batches API
at half price; it is listed here at the standard price like every other model.
"""
import csv
from collections import defaultdict
from pathlib import Path

USAGE = Path("ocr-results-v2/token_usage.csv")
OUT = Path("evaluations/v2/costs.csv")

# usage-log label -> (result folder, input $/M, output $/M)
PRICES = {
    "google/gemini-4-hydrogen#low": ("google-gemini-4-hydrogen", 1.50, 7.50),
    "google/gemini-3.8-flash": ("google-gemini-3.8-flash", 0.825, 4.125),
    "google/gemini-3.5-flash-lite": ("google-gemini-3.5-flash-lite", 0.30, 2.50),
    "claude-sonnet-5-5#low#batch": ("anthropic-claude-sonnet-5.5", 2.00, 10.00),
    "anthropic/claude-haiku-5.5": ("anthropic-claude-haiku-5.5", 0.10, 0.50),
    "openai/gpt-6-luna": ("openai-gpt-6-luna", 0.10, 0.50),
    "qwen/qwen3.8-flash": ("qwen-qwen3.8-flash", 0.15, 0.47),
    "qwen/qwen4-35b-a3b": ("qwen-qwen4-35b-a3b", 0.02, 0.15),
    "deepseek/deepseek-v4.1-flash-1214": ("deepseek-deepseek-v4.1-flash-1214", 0.034, 0.60),
    "mistralai/mistral-5-flash": ("mistralai-mistral-5-flash", 0.084, 0.24),
    "mistralai/mistral-5-nano": ("mistralai-mistral-5-nano", 0.042, 0.12),
    "nvidia/nemotron-3.5-super-vl": ("nvidia-nemotron-3.5-super-vl", 0.15, 0.47),
}


def main():
    totals = defaultdict(lambda: [0, 0, 0])
    with USAGE.open(newline="") as f:
        for r in csv.DictReader(f):
            label = r["model"].replace("#zeroshot", "").replace("#prompt_v2", "")
            if label in PRICES:
                t = totals[label]
                t[0] += int(r["prompt_tokens"] or 0)
                t[1] += int(r["completion_tokens"] or 0)
                t[2] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "pages", "input_tokens_per_page", "output_tokens_per_page",
                    "input_price_per_m", "output_price_per_m", "cost_per_1k"])
        for label, (slug, pin, pout) in PRICES.items():
            tin, tout, n = totals[label]
            if not n:
                continue
            cost = 1000 * (tin / n * pin + tout / n * pout) / 1e6
            w.writerow([slug, n, round(tin / n), round(tout / n), pin, pout, f"{cost:.2f}"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
