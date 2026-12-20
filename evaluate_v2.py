#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["rapidfuzz", "numpy"]
# ///
"""InkBench 2.0 scorer.

Usage:
  uv run evaluate_v2.py                 # score every model in ocr-results/
  uv run evaluate_v2.py MODEL [MODEL]   # score only these model folders
  INKBENCH_HYPS=ocr-results-v2 INKBENCH_OUT=evaluations/v2 uv run evaluate_v2.py

Scores are always recomputed from the reference and output files; nothing is cached.

Per page (after normalization, see `normalize`):
  accuracy        max(0, 1 - edit_distance / len(ref))       capped character accuracy
  word_recall     share of reference words found in the output (order-free)
  word_precision  share of output words found in the reference (order-free)
  key_recall      word_recall restricted to names and numbers in the reference
  failure         empty output (refusal), or uncapped CER > 1 (e.g. runaway repetition)

An empty output file is a refusal and scores 0 on accuracy and recall. A missing output
file means the request never completed (connection error, timeout); rerun the model
until every page has a file. Models with missing pages are listed as incomplete and
left out of the ranking.

Two leaderboards are written: the full 400 pages (leaderboard.csv) and the 200 printed
pages, book and other typed/printed (leaderboard_printed.csv). A model run only on the
printed pages, such as a traditional OCR engine, is ranked on the printed board only. Model scores are means over pages, each page weighted equally. 95% CIs come from a bootstrap that resamples pages
within document type, with the same draws for every model.
"""
import csv
import html
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

BENCHMARK_CSV = Path("benchmark.csv")
REF_DIR = Path("benchmark-txt")
HYPS_ROOT = Path(os.environ.get("INKBENCH_HYPS", "ocr-results"))
OUT_DIR = Path(os.environ.get("INKBENCH_OUT", "evaluations/v2"))
BOOTSTRAP_REPS = 2000
SEED = 20261220

TYPE_ORDER = ["BOOK_PAGE", "HANDWRITTEN", "MIXED", "OTHER_TYPED_OR_PRINTED"]
TYPE_LABELS = {
    "BOOK_PAGE": "book",
    "HANDWRITTEN": "handwritten",
    "MIXED": "mixed",
    "OTHER_TYPED_OR_PRINTED": "other",
}

# Leaderboard tracks. "printed" lets OCR engines that only handle print be ranked on the
# book and other typed/printed pages, alongside every other model's score on those pages.
TRACKS = {
    "full": set(TYPE_ORDER),
    "printed": {"BOOK_PAGE", "OTHER_TYPED_OR_PRINTED"},
}

# Folders in ocr-results/ that are not model runs
SKIP_DIRS = {"__pycache__"}

# ---------- normalization ----------
LIGATURES = {"æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ß": "ss", "ſ": "s", "ﬁ": "fi", "ﬂ": "fl"}

_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_CODE_FENCE = re.compile(r"^[ \t]*```[\w-]*[ \t]*$", re.M)
_TABLE_RULE_CHARS = set(" \t|:-")
_META = re.compile(r"\[\[[^\]]*\]\]|\[\?+\]")  # [[shorthand]], [?], [???]
_EDITORIAL = re.compile(r"\[\*|\*\]|\[-|-\]")  # unwrap [* marginal *] and [-deleted-]
_MD = re.compile(r"\*\*|__|^[ \t]*#+[ \t]*", re.M)
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def fold(text: str) -> str:
    """Unicode-normalize and fold accents (ü -> u) and ligatures (æ -> ae)."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(LIGATURES.get(ch, ch) for ch in text)
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def strip_markup(text: str) -> str:
    """Remove markdown, HTML and editorial markup, keeping the transcribed words."""
    if _HTML_TAG.search(text):  # some OCR models return tables and paragraphs as HTML
        text = html.unescape(_HTML_TAG.sub(" ", text))
    text = _CODE_FENCE.sub(" ", text)
    # Markdown table rules such as |:---|---|; a per-line check avoids regex backtracking
    text = "\n".join(
        " " if "---" in line and set(line) <= _TABLE_RULE_CHARS else line
        for line in text.split("\n")
    )
    text = _META.sub(" ", text)
    text = _EDITORIAL.sub(" ", text)
    text = _MD.sub(" ", text)
    return text.replace("|", " ")


def normalize(text: str) -> str:
    """Lowercase alphanumeric words separated by single spaces."""
    return _NON_ALNUM.sub(" ", fold(strip_markup(text)).lower()).strip()


# Capitalized words that are rarely names; skipped when picking out names and numbers
KEY_STOPWORDS = set("""
a an and as at be but by for from he her his i if in is it its may mr mrs miss ms my no
not of on or our she so that the their then there these they this to was we were which
who will with you your dear sir yours do dr st co esq gen capt col lt
""".split())


def key_terms(raw_ref: str) -> Counter:
    """Names and numbers: capitalized words and anything containing a digit."""
    keys = Counter()
    for tok in fold(strip_markup(raw_ref)).split():
        tok = tok.strip(".,;:!?\"'()[]{}<>*")
        if not tok:
            continue
        word = _NON_ALNUM.sub("", tok.lower())
        if not word:
            continue
        if any(c.isdigit() for c in tok):
            keys[word] += 1
        elif tok[0].isupper() and len(word) > 1 and word not in KEY_STOPWORDS:
            keys[word] += 1
    return keys


def overlap(a: Counter, b: Counter) -> int:
    return sum((a & b).values())


# ---------- scoring ----------
def score_page(raw_ref: str, raw_hyp):
    ref = normalize(raw_ref)
    ref_words = Counter(ref.split())
    keys = key_terms(raw_ref)
    if raw_hyp is None:
        return None
    if not raw_hyp.strip():
        return dict(accuracy=0.0, cer_raw=1.0, word_recall=0.0, word_precision=np.nan,
                    key_recall=0.0 if keys else np.nan, failure=1)
    hyp = normalize(raw_hyp)
    hyp_words = Counter(hyp.split())
    cer = Levenshtein.distance(ref, hyp) / max(len(ref), 1)
    hit = overlap(ref_words, hyp_words)
    return dict(
        accuracy=max(0.0, 1.0 - cer),
        cer_raw=cer,
        word_recall=hit / max(sum(ref_words.values()), 1),
        word_precision=hit / sum(hyp_words.values()) if hyp_words else np.nan,
        key_recall=overlap(keys, hyp_words) / sum(keys.values()) if keys else np.nan,
        failure=int(cer > 1.0),
    )


def load_benchmark():
    with BENCHMARK_CSV.open(newline="", encoding="utf-8") as f:
        rows = [(r["image_name"].strip(), r["type"].strip()) for r in csv.DictReader(f)]
    seen, out = set(), []
    for img, typ in rows:
        if img and img not in seen:
            seen.add(img)
            out.append((img, typ))
    return out


def read(path: Path):
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else None


def bootstrap_indices(types, reps, rng):
    """Stratified resamples of page indices, shared across models."""
    types = np.asarray(types)
    strata = [np.flatnonzero(types == t) for t in TYPE_ORDER if (types == t).any()]
    return np.stack([
        np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        for _ in range(reps)
    ])


def main():
    bench = load_benchmark()
    images = [img for img, _ in bench]
    types = [typ for _, typ in bench]
    refs = {img: read(REF_DIR / f"{Path(img).stem}.txt") for img in images}
    missing_refs = [img for img, r in refs.items() if r is None]
    if missing_refs:
        sys.exit(f"Missing reference files: {missing_refs[:5]}")

    models = sys.argv[1:] or sorted(
        p.name for p in HYPS_ROOT.iterdir() if p.is_dir() and p.name not in SKIP_DIRS
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    page_rows, scores = [], {}
    for m in models:
        scores[m] = {}
        for img, typ in bench:
            s = score_page(refs[img], read(HYPS_ROOT / m / f"{Path(img).stem}.txt"))
            if s is not None:
                scores[m][img] = s
                page_rows.append({"model": m, "image_name": img, "type": typ, **s})
    if not page_rows:
        sys.exit("No model outputs found")
    with (OUT_DIR / "scores_by_page.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(page_rows[0]))
        w.writeheader()
        w.writerows(page_rows)

    for track, track_types in TRACKS.items():
        track_bench = [(img, typ) for img, typ in bench if typ in track_types]
        rng = np.random.default_rng(SEED)
        boot = bootstrap_indices([typ for _, typ in track_bench], BOOTSTRAP_REPS, rng)
        board = [row for m in models if (row := summarize(m, scores[m], track_bench, boot))]
        board.sort(key=lambda r: (-r["complete"], -r["accuracy"]))
        name = "leaderboard.csv" if track == "full" else f"leaderboard_{track}.csv"
        with (OUT_DIR / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(board[0]))
            w.writeheader()
            for r in board:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        print_board(track, track_types, len(track_bench), board)


def summarize(model, page_scores, track_bench, boot):
    """Leaderboard row for one model on one track, or None if it has no pages there."""
    pages = [(page_scores[img], typ) for img, typ in track_bench if img in page_scores]
    if not pages:
        return None
    complete = len(pages) == len(track_bench)
    acc = np.array([p["accuracy"] for p, _ in pages])
    row = {
        "model": model,
        "complete": int(complete),
        "pages": len(pages),
        "accuracy": acc.mean(),
        "ci_low": np.nan,
        "ci_high": np.nan,
    }
    if complete:  # paired bootstrap needs the full page set
        row["ci_low"], row["ci_high"] = np.percentile(acc[boot].mean(axis=1), [2.5, 97.5])
    for t in TYPE_ORDER:
        vals = [p["accuracy"] for p, ty in pages if ty == t]
        row[TYPE_LABELS[t]] = np.mean(vals) if vals else np.nan
    for k in ["word_recall", "word_precision", "key_recall"]:
        row[k] = np.nanmean([p[k] for p, _ in pages])
    row["failure_rate"] = np.mean([p["failure"] for p, _ in pages])
    return row


def print_board(track, track_types, n_pages, board):
    cols = [TYPE_LABELS[t] for t in TYPE_ORDER if t in track_types]
    header = (f"{'model':45s} {'pages':>5s} {'acc':>5s} {'95% CI':>11s} "
              + "".join(f"{c[:5]:>6s}" for c in cols)
              + f" {'w_rec':>5s} {'w_pre':>5s} {'key':>5s} {'fail':>5s}")
    print(f"\n== {track} track ({n_pages} pages) ==\n{header}")
    shown_incomplete = False
    for r in board:
        if not r["complete"] and not shown_incomplete:
            print(f"\nIncomplete runs (not ranked; rerun to fill missing pages):\n{header}")
            shown_incomplete = True
        ci = f"{r['ci_low']:.3f}-{r['ci_high']:.3f}" if r["complete"] else f"{'':11s}"
        print(f"{r['model']:45s} {r['pages']:5d} {r['accuracy']:5.3f} {ci} "
              + "".join(f"{r[c]:6.3f}" for c in cols)
              + f" {r['word_recall']:5.3f} {r['word_precision']:5.3f} {r['key_recall']:5.3f} {r['failure_rate']:5.3f}")

if __name__ == "__main__":
    main()
