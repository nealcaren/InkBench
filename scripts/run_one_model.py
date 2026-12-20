#!/usr/bin/env python3
"""Generic driver: transcribe the InkBench corpus with one model/config.

Usage:
  python run_one_model.py MODEL_ID OUTPUT_SLUG [--effort=minimal|low|medium|high]
                          [--zero-shot] [--images=LIST_FILE]
"""
import argparse
import csv
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from few_shot_ocr import transcribe_historical_document


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("slug")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--zero-shot", action="store_true", help="omit the few-shot example images")
    ap.add_argument("--images", help="file listing image names to run (default: all)")
    ap.add_argument("--printed-only", action="store_true",
                    help="run only the printed-track pages (book and other typed/printed)")
    ap.add_argument("--out-root", default="ocr-results", help="folder for outputs and token_usage.csv")
    ap.add_argument("--prompt", help="file with a system prompt to use instead of the built-in one")
    args = ap.parse_args()

    reasoning = {"effort": args.effort} if args.effort else None
    label = f"{args.model}#{args.effort}" if args.effort else args.model
    if args.zero_shot:
        label += "#zeroshot"
    prompt = Path(args.prompt).read_text(encoding="utf-8") if args.prompt else None
    if args.prompt:
        label += f"#{Path(args.prompt).stem}"

    images_dir = Path("benchmark-images")
    out_root = Path(args.out_root)
    out_dir = out_root / args.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    usage_log = out_root / "token_usage.csv"
    if not usage_log.exists():
        with open(usage_log, "w", newline="") as f:
            csv.writer(f).writerow(["image", "model", "prompt_tokens", "completion_tokens", "total_tokens"])

    def log_usage(name, usage):
        with open(usage_log, "a", newline="") as f:
            csv.writer(f).writerow([
                name, label,
                usage.get("prompt_tokens", ""),
                usage.get("completion_tokens", ""),
                usage.get("total_tokens", ""),
            ])

    def transcribe(img):
        out_path = out_dir / f"{img.stem}.txt"
        if out_path.exists() and out_path.stat().st_size > 0:
            return img.name, "SKIP"
        try:
            text, usage = transcribe_historical_document(
                str(img), model=args.model, return_usage=True, reasoning=reasoning,
                samples_folder=None if args.zero_shot else "samples",
                system_prompt_override=prompt,
            )
            out_path.write_text(text or "", encoding="utf-8")
            if usage:
                log_usage(img.name, usage)
            return img.name, "OK"
        except Exception as e:
            traceback.print_exc()
            return img.name, f"FAIL: {e}"

    images = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    if args.images:
        wanted = set(Path(args.images).read_text().split())
        images = [p for p in images if p.name in wanted]
    if args.printed_only:
        with open("benchmark.csv", newline="", encoding="utf-8") as f:
            printed = {r["image_name"] for r in csv.DictReader(f)
                       if r["type"] in ("BOOK_PAGE", "OTHER_TYPED_OR_PRINTED")}
        images = [p for p in images if p.name in printed]
    print(f"[{args.slug}] Running {args.model} (effort={args.effort}) on {len(images)} images, workers={args.workers}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(transcribe, img): img for img in images}
        for fut in as_completed(futures):
            name, status = fut.result()
            done += 1
            print(f"[{args.slug}] [{done}/{len(images)}] {status} {name}", flush=True)
    print(f"[{args.slug}] Done.")


if __name__ == "__main__":
    main()
