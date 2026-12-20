#!/usr/bin/env python3
"""Run one local OCR model over the InkBench pages with vLLM and write one .txt per page.

  python run_vllm_ocr.py MODEL_KEY --root $W/inkbench [--printed-only] [--time-budget-min 150]

MODEL_KEY is a key of MODELS below. Each model gets the prompt its model card or official
package documents, not the InkBench transcription guide, except the general VLM, which gets
the same InkBench 2.0 prompt as the API models. Raw output goes to results/<slug>/raw/ and
plain text to results/<slug>/<page>.txt; the scorer strips markdown, and HTML is converted
to text here.

Pages already written are skipped, so a rerun resumes. Exit 0 when every page is done,
3 when the time budget ran out first, 1 on failure.
"""
import argparse
import csv
import html
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

PRINTED_TYPES = {"BOOK_PAGE", "OTHER_TYPED_OR_PRINTED"}
USER_TEXT = "Provide a complete transcript of this item"  # InkBench 2.0 user turn


def olmocr_prompt():
    from olmocr.prompts import build_no_anchoring_v4_yaml_prompt
    return build_no_anchoring_v4_yaml_prompt()


def chandra_prompt():
    # chandra/prompts.py loaded directly: importing the chandra package pulls in its full dependency set
    import importlib.util
    pkg_dir = Path(importlib.util.find_spec("chandra").submodule_search_locations[0])  # finds without importing
    spec = importlib.util.spec_from_file_location("chandra_prompts", pkg_dir / "prompts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PROMPT_MAPPING["ocr"]


def dots_prompt():
    # prompts.py from the dots.mocr repository, fetched by fetch.sl
    import importlib.util
    spec = importlib.util.spec_from_file_location("dots_prompts", ROOT / "cards" / "dots_mocr_prompts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.dict_promptmode_to_prompt["prompt_ocr"]


def inkbench_prompt():
    return (ROOT / "prompt_v2.md").read_text(encoding="utf-8")


def ovis_prompt():
    # prompts/plain_ocr.txt from the OvisOCR3 repository, fetched into cards/
    return (ROOT / "cards" / "ovis_plain_ocr.txt").read_text(encoding="utf-8")


# Settings follow each model card or official package (checked 2026-12-20).
# slug: output folder; prompt: callable -> user text ("" sends the image alone);
# system: callable -> system prompt; max_side: cap on the long edge; max_area: cap on pixels;
# thinking: value for the chat template's enable_thinking (None leaves the template default)
MODELS = {
    "chandra-ocr-2": dict(  # chandra.prompts OCR_PROMPT; chandra.model.vllm defaults
        hf="datalab-to/chandra-ocr-2", slug="local-chandra-ocr-2", prompt=chandra_prompt,
        temperature=0.0, top_p=0.1, max_tokens=12384, max_area=3072 * 2048, html=True),
    "dots.mocr": dict(  # dots_mocr/utils/prompts.py prompt_ocr
        hf="rednote-hilab/dots.mocr", slug="local-dots.mocr", prompt=dots_prompt,
        temperature=0.1, top_p=0.9, max_tokens=16384, trust_remote_code=True, content_format="string"),
    "ovisocr3": dict(  # model card: plain_ocr prompt, thinking off, 448^2-2880^2 pixels
        hf="ATH-MaaS/OvisOCR3", slug="local-ovisocr3", prompt=ovis_prompt, thinking=False,
        temperature=0.0, max_tokens=16384, max_area=2880 * 2880, html=True),
    "olmocr-2": dict(  # olmocr.prompts build_no_anchoring_v4_yaml_prompt; 1288 px long edge
        hf="allenai/olmOCR-2-7B-1025", slug="local-olmocr-2", prompt=olmocr_prompt,
        temperature=0.1, max_tokens=8000, max_side=1288, front_matter=True, html=True),
    "lightonocr-3": dict(  # model card: empty prompt, thinking off, 2048 px long edge
        hf="lightonai/LightOnOCR-3-4B", slug="local-lightonocr-3-4b", prompt=lambda: "", thinking=False,
        temperature=0.2, top_p=0.9, max_tokens=8192, max_side=2048, trust_remote_code=True),
    "qwen4-35b-a3b": dict(  # InkBench 2.0 prompt; thinking on as in the API run; card's thinking-mode sampling
        hf="Qwen/Qwen4-35B-A3B-FP8", slug="local-qwen4-35b-a3b-fp8", prompt=lambda: USER_TEXT,
        system=inkbench_prompt, temperature=1.0, top_p=0.95, top_k=20, max_tokens=32768,
        trust_remote_code=True, think_tags=True),
    "qwen3.5-9b": dict(  # InkBench 2.0 prompt; thinking on (default); card's thinking-mode general settings
        hf="Qwen/Qwen3.5-9B", slug="local-qwen3.5-9b", prompt=lambda: USER_TEXT,
        system=inkbench_prompt, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5,
        max_tokens=32768, think_tags=True),
}


class _Text(HTMLParser):
    """HTML to plain text, keeping a line break at each block element and table cell."""
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section"}

    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


# Chandra describes pictures inside <div data-label="Image">; its own text export drops these blocks
_PICTURE_BLOCK = re.compile(r'(?s)<div[^>]*data-label="(?:Image|Figure|Picture)"[^>]*>.*?</div>')


def html_to_text(s):
    if "<" not in s:
        return s
    s = _PICTURE_BLOCK.sub("\n", s)
    p = _Text()
    p.feed(s)
    return re.sub(r"\n{3,}", "\n\n", html.unescape("".join(p.parts))).strip()


def clean(raw, cfg):
    text = raw
    if cfg.get("think_tags"):
        # generated with special tokens kept, so the reasoning ends at the last </think>
        text = text.rsplit("</think>", 1)[-1]
        text = re.sub(r"<\|[^|>]*\|>|</?think>", "", text)
    if cfg.get("front_matter"):
        text = re.sub(r"(?s)\A---\n.*?\n---\n?", "", text)
    if cfg.get("html"):
        text = html_to_text(text)
    return text.strip()


def load_image(path, cfg):
    img = Image.open(path).convert("RGB")
    side, area = cfg.get("max_side"), cfg.get("max_area")
    if side and max(img.size) > side:
        img.thumbnail((side, side), Image.LANCZOS)
    if area and img.width * img.height > area:
        scale = (area / (img.width * img.height)) ** 0.5
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    return img


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--printed-only", action="store_true")
    ap.add_argument("--limit", type=int, help="first N pages only (smoke test)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--time-budget-min", type=float, default=150)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--reclean", action="store_true", help="rewrite page text from saved raw output; no model")
    args = ap.parse_args()
    ROOT = args.root
    cfg = MODELS[args.model]
    start = time.monotonic()

    with open(ROOT / "benchmark.csv", newline="", encoding="utf-8") as f:
        pages = [(r["image_name"], r["type"]) for r in csv.DictReader(f)]
    if args.printed_only:
        pages = [p for p in pages if p[1] in PRINTED_TYPES]
    if args.limit:
        pages = pages[: args.limit]
    out_dir = ROOT / "results" / cfg["slug"]
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    if args.reclean:
        for raw in sorted((out_dir / "raw").glob("*.txt")):
            (out_dir / raw.name).write_text(clean(raw.read_text(encoding="utf-8"), cfg), encoding="utf-8")
        print(f"recleaned {len(list((out_dir / 'raw').glob('*.txt')))} pages")
        return 0
    todo = [img for img, _ in pages if not (out_dir / f"{Path(img).stem}.txt").exists()]
    print(f"{args.model}: {len(todo)} of {len(pages)} pages to do", flush=True)
    if not todo:
        return 0

    from vllm import LLM, SamplingParams
    prompt = cfg["prompt"]()
    system = cfg["system"]() if cfg.get("system") else None
    llm_kwargs = dict(model=cfg["hf"], gpu_memory_utilization=args.gpu_mem, max_model_len=32768 + 8192,
                      limit_mm_per_prompt={"image": 1}, trust_remote_code=cfg.get("trust_remote_code", False))
    llm = LLM(**llm_kwargs)
    # Keep special tokens for reasoning models so </think> survives and the answer can be split off
    params = SamplingParams(temperature=cfg["temperature"], top_p=cfg.get("top_p", 1.0),
                            top_k=cfg.get("top_k", -1), presence_penalty=cfg.get("presence_penalty", 0.0),
                            max_tokens=cfg["max_tokens"],
                            skip_special_tokens=not cfg.get("think_tags", False))
    chat_kwargs = {}
    if cfg.get("content_format"):
        chat_kwargs["chat_template_content_format"] = cfg["content_format"]
    if cfg.get("thinking") is not None:
        chat_kwargs["chat_template_kwargs"] = {"enable_thinking": cfg["thinking"]}
    print(f"model loaded in {time.monotonic() - start:.0f}s", flush=True)

    done = failed = 0
    budget = args.time_budget_min * 60
    for i in range(0, len(todo), args.batch):
        if time.monotonic() - start > budget:
            print(f"time budget reached after {done} pages", flush=True)
            return 3
        chunk = todo[i: i + args.batch]
        convs = []
        for img in chunk:
            content = [{"type": "image_pil", "image_pil": load_image(ROOT / "benchmark-images" / img, cfg)}]
            if prompt:
                content.append({"type": "text", "text": prompt})
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
            convs.append(msgs)
        outs = llm.chat(convs, params, use_tqdm=False, **chat_kwargs)
        for img, out in zip(chunk, outs):
            stem = Path(img).stem
            if not out.outputs:
                failed += 1
                continue
            raw = out.outputs[0].text
            (out_dir / "raw" / f"{stem}.txt").write_text(raw, encoding="utf-8")
            (out_dir / f"{stem}.txt").write_text(clean(raw, cfg), encoding="utf-8")
            done += 1
        print(f"{done + failed}/{len(todo)} pages ({failed} failed), {time.monotonic() - start:.0f}s", flush=True)
        if i == 0 and failed == len(chunk):
            print("first batch failed entirely; stopping", flush=True)
            return 1
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
