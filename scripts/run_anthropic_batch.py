#!/usr/bin/env python3
"""Transcribe the InkBench corpus with a Claude model through the Anthropic Message Batches API.

Batches cost 50% of standard prices. Uses the same zero-shot setup as run_one_model.py with
--zero-shot --prompt: the system prompt from a file, then one user turn with the request text
and the image.

Usage:
  python run_anthropic_batch.py submit MODEL_ID SLUG [--effort=low] [--prompt=scripts/prompt_v2.md]
  python run_anthropic_batch.py collect SLUG

`submit` sends every page that has no output file yet, split into batches under the 256 MB
request limit, and records the batch IDs in OUT_ROOT/SLUG/_batches.json. `collect` waits for
those batches and writes the results. A refusal is written as an empty file (scored as a
refusal); an errored or expired request writes nothing, so the next `submit` resends it.
"""
import argparse
import base64
import csv
import json
import time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

IMAGES_DIR = Path("benchmark-images")
OUT_ROOT = Path("ocr-results-v2")
USER_TEXT = "Provide a complete transcript of this item"  # same as scripts/few_shot_ocr.py
MAX_BATCH_BYTES = 200_000_000  # stay well under the 256 MB batch limit


def batches_file(slug):
    return OUT_ROOT / slug / "_batches.json"


def submit(args):
    client = anthropic.Anthropic()
    system = Path(args.prompt).read_text(encoding="utf-8")
    out_dir = OUT_ROOT / args.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted(IMAGES_DIR.glob("*.jpg")) if not (out_dir / f"{p.stem}.txt").exists()]
    print(f"{len(todo)} pages to submit")

    chunks, chunk, size = [], [], 0
    for img in todo:
        data = base64.standard_b64encode(img.read_bytes()).decode("ascii")
        if chunk and size + len(data) > MAX_BATCH_BYTES:
            chunks.append(chunk)
            chunk, size = [], 0
        chunk.append((img.stem, data))
        size += len(data)
    if chunk:
        chunks.append(chunk)

    params = {"output_config": {"effort": args.effort}} if args.effort else {}
    record = json.loads(batches_file(args.slug).read_text()) if batches_file(args.slug).exists() else {}
    record.update({"model": args.model, "effort": args.effort, "prompt": args.prompt})
    record.setdefault("batch_ids", [])
    for chunk in chunks:
        batch = client.messages.batches.create(requests=[
            Request(
                custom_id=stem,
                params=MessageCreateParamsNonStreaming(
                    model=args.model,
                    max_tokens=16000,
                    system=system,
                    messages=[{"role": "user", "content": [
                        {"type": "text", "text": USER_TEXT},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                    ]}],
                    **params,
                ),
            )
            for stem, data in chunk
        ])
        record["batch_ids"].append(batch.id)
        print(f"submitted {batch.id} with {len(chunk)} pages")
    batches_file(args.slug).write_text(json.dumps(record, indent=2))


def collect(args):
    client = anthropic.Anthropic()
    record = json.loads(batches_file(args.slug).read_text())
    label = record["model"] + (f"#{record['effort']}" if record.get("effort") else "") + "#batch"
    out_dir = OUT_ROOT / args.slug
    usage_log = OUT_ROOT / "token_usage.csv"
    if not usage_log.exists():
        with open(usage_log, "w", newline="") as f:
            csv.writer(f).writerow(["image", "model", "prompt_tokens", "completion_tokens", "total_tokens"])

    for batch_id in record["batch_ids"]:
        while (batch := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
            counts = batch.request_counts
            print(f"{batch_id}: {batch.processing_status}, {counts.processing} processing, {counts.succeeded} done", flush=True)
            time.sleep(60)
        written = refused = failed = 0
        for result in client.messages.batches.results(batch_id):
            path = out_dir / f"{result.custom_id}.txt"
            if path.exists():
                continue
            if result.result.type != "succeeded":
                failed += 1  # errored / canceled / expired: leave missing so submit resends it
                continue
            msg = result.result.message
            if msg.stop_reason == "refusal":
                path.write_text("", encoding="utf-8")
                refused += 1
            else:
                path.write_text("".join(b.text for b in msg.content if b.type == "text"), encoding="utf-8")
                written += 1
            with open(usage_log, "a", newline="") as f:
                u = msg.usage
                csv.writer(f).writerow([f"{result.custom_id}.jpg", label, u.input_tokens, u.output_tokens,
                                        u.input_tokens + u.output_tokens])
        print(f"{batch_id}: wrote {written}, refusals {refused}, failed {failed}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("model")
    s.add_argument("slug")
    s.add_argument("--effort", default=None)
    s.add_argument("--prompt", default="scripts/prompt_v2.md")
    c = sub.add_parser("collect")
    c.add_argument("slug")
    args = ap.parse_args()
    submit(args) if args.cmd == "submit" else collect(args)


if __name__ == "__main__":
    main()
