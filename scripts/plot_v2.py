#!/usr/bin/env python3
"""InkBench 2.0 cost vs. accuracy plot (cost_vs_accuracy_v2.png).

Reads evaluations/v2/leaderboard.csv and evaluations/v2/costs.csv. One dot per model with a
complete 400-page run and a known cost, labeled by name; the README table carries the values.
"""
import csv

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

LEADERBOARD = "evaluations/v2/leaderboard.csv"
COSTS = "evaluations/v2/costs.csv"
OUT = "cost_vs_accuracy_v2.png"

NAMES = {
    "google-gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "google-gemini-3.8-flash": "Gemini 3.8 Flash",
    "google-gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "anthropic-claude-sonnet-5.5": "Claude Sonnet 5.5",
    "anthropic-claude-haiku-5.5": "Claude Haiku 5.5",
    "openai-gpt-6-luna": "GPT-6 Luna",
    "qwen-qwen3.8-flash": "Qwen3.8 Flash",
    "qwen-qwen4-35b-a3b": "Qwen4-35B-A3B",
    "deepseek-deepseek-v4.1-flash-1214": "DeepSeek V4.1 Flash",
    "mistralai-mistral-5-flash": "Mistral 5 Flash",
    "mistralai-mistral-5-nano": "Mistral 5 Nano",
    "nvidia-nemotron-3.5-super-vl": "Nemotron 3.5 Super VL",
}
# Label offsets in points, set by eye so names don't collide
OFFSETS = {
    "google-gemini-3.8-flash": (-8, 9),
    "anthropic-claude-sonnet-5.5": (-10, -1),
    "google-gemini-4-hydrogen": (-8, 7),
    "deepseek-deepseek-v4.1-flash-1214": (8, -3),
    "anthropic-claude-haiku-5.5": (-8, -12),
    "qwen-qwen3.8-flash": (8, -10),
    "google-gemini-3.5-flash-lite": (8, 4),
    "mistralai-mistral-5-flash": (8, 3),
    "mistralai-mistral-5-nano": (8, -4),
}
LEFT_ALIGNED = {"google-gemini-3.8-flash", "anthropic-claude-sonnet-5.5", "google-gemini-4-hydrogen",
                "anthropic-claude-haiku-5.5"}

SURFACE, INK, INK_2, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def main():
    with open(LEADERBOARD, newline="") as f:
        acc = {r["model"]: float(r["accuracy"]) for r in csv.DictReader(f) if r["complete"] == "1"}
    with open(COSTS, newline="") as f:
        cost = {r["model"]: float(r["cost_per_1k"]) for r in csv.DictReader(f)}
    models = [m for m in NAMES if m in acc and m in cost]

    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.scatter([cost[m] for m in models], [acc[m] for m in models], s=64, color=SERIES,
               edgecolor=SURFACE, linewidth=2, zorder=3)
    for m in models:
        dx, dy = OFFSETS.get(m, (8, -3))
        ax.annotate(NAMES[m], (cost[m], acc[m]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, color=INK_2, ha="right" if m in LEFT_ALIGNED else "left", va="center")

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_xlim(0.5, 40)
    ax.set_ylim(0.82, 0.955)
    ax.set_xlabel("Cost per 1,000 images (standard API price, log scale)", color=INK_2, fontsize=10)
    ax.set_ylabel("Accuracy (1 − capped CER)", color=INK_2, fontsize=10)
    ax.set_title("InkBench 2.0: accuracy vs. cost, 400 historical pages", color=INK, fontsize=12,
                 loc="left", pad=12)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.tight_layout()
    fig.savefig(OUT, facecolor=SURFACE)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
