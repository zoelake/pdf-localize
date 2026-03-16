import os
import re
import json
import time
import random
import base64
import warnings
from io import BytesIO
from pathlib import Path
import concurrent.futures
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from pdf2image import convert_from_path, pdfinfo_from_path
from openai import OpenAI
import openai
import easyocr
import numpy as np
from tqdm import tqdm

warnings.filterwarnings("ignore", message="'pin_memory' argument is set as true but not supported on MPS")

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), max_retries=6)

# OCR reader — initialized lazily after source language is known
reader = None

# === CONFIG ===
FONT_PATH = "fonts/Roboto-Regular.ttf"   # path to a .ttf font file
MAX_FONT_SIZE = 40                       # largest font size to try
MIN_FONT_SIZE = 8                        # floor — may still clip but avoids crash
LINE_SPACING = 2                         # extra pixels between lines
PAD_X, PAD_Y = 6, 4                      # padding for white box
Y_THRESHOLD = 35
OCR_CONFIDENCE_THRESHOLD = 0.3  # below this → likely gibberish

# easyOCR uses non-standard codes for CJK — map to readable labels for prompts
_EASYOCR_LABELS = {"ch_sim": "Simplified Chinese", "ch_tra": "Traditional Chinese"}

def lang_label(code: str) -> str:
    return _EASYOCR_LABELS.get(code, code)


# === APPROVED MODELS ===
# char_limit: maximum OCR input characters per batch. derived from the output token cap:
#   safe_input_chars = max_output_tokens × 0.9 × 4 (English chars/token) ÷ expansion_factor
#   dense scripts (CJK, Hangul) tokenise at ~1 char/token — far denser than Latin scripts —
#   so char count is the right proxy for input tokens, not a "÷4" estimate
#
# max_output_tokens: passed directly to the API. hard ceiling on the response length.
#   without this the model uses its default max, which can be hit when a batch is large,
#   causing the response to truncate mid-stream and producing a block count mismatch
#
# PROMPT_OVERHEAD_CHARS accounts for system message + prompt preamble + [END] separators
PROMPT_OVERHEAD_CHARS = 2_000
APPROVED_MODELS = {
    "gpt-4o": {
        "char_limit": 29_000,       # output cap: 16 384 tokens → 29k accounts for ~2x dense-script expansion
        "max_output_tokens": 16_384,
        "description": "Best quality, full context, recommended default",
    },
    "gpt-4-turbo": {
        "char_limit": 9_000,        # output cap: 4 096 tokens → ~9k safe input chars
        "max_output_tokens": 4_096,
        "description": "Comparable quality to gpt-4o, slightly older",
    },
    "o3": {
        "char_limit": 100_000,      # output cap: 100k tokens → ~100k safe input chars
        "max_output_tokens": 65_536,
        "description": "Reasoning model — slower but most accurate for difficult passages",
    },
}

ACTIVE_MODEL = "gpt-4o"
assert ACTIVE_MODEL in APPROVED_MODELS, (
    f"Model '{ACTIVE_MODEL}' is not approved. Choose from: {list(APPROVED_MODELS)}"
)
BATCH_CHAR_LIMIT = APPROVED_MODELS[ACTIVE_MODEL]["char_limit"]

def _detect_gpu() -> bool:
    try:
        import torch
        if torch.cuda.is_available():
            return True
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True
    except ImportError:
        pass
    return False

def init_reader(source_lang: str, use_gpu: bool = True):
    global reader
    if reader is None:
        langs = [source_lang] if source_lang == "en" else [source_lang, "en"]
        gpu = use_gpu and _detect_gpu()
        print(f"Initializing EasyOCR for languages: {langs} (gpu={gpu})")
        reader = easyocr.Reader(langs, gpu=gpu)

def detect_source_language(pdf_path: str) -> tuple:
    images = convert_from_path(pdf_path, dpi=72, first_page=1, last_page=1)
    img = images[0]
    img.thumbnail((1024, 1024))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a language identification assistant."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": (
                    'What language is the primary text in this image? '
                    'Reply with only JSON: {"code": "<iso-code>", "name": "<English name>"}. '
                    'For CJK use EasyOCR codes: ch_sim, ch_tra.'
                )},
            ]},
        ],
        max_tokens=50,
    )
    try:
        raw = response.choices[0].message.content.strip()
        raw = re.sub(r'^```[a-z]*\s*|\s*```$', '', raw, flags=re.DOTALL).strip()
        data = json.loads(raw)
        return data["code"], data["name"]
    except (json.JSONDecodeError, KeyError) as e:
        raise RuntimeError(f"Language detection failed — unexpected GPT response: {response.choices[0].message.content!r}") from e

def load_lang_cache(lang_file: str):
    if os.path.exists(lang_file):
        with open(lang_file) as f:
            data = json.load(f)
        return data["source_lang"], data["source_lang_name"]
    return None

def save_lang_cache(lang_file: str, code: str, name: str, detected_by: str = "gpt4o-vision"):
    with open(lang_file, "w") as f:
        json.dump({"source_lang": code, "source_lang_name": name, "detected_by": detected_by}, f)

def load_state(state_file):
    if os.path.exists(state_file):
        with open(state_file, "r") as f:
            return json.load(f).get("last_completed", 0)
    return 0

def save_state(page_num, state_file):  # page_num is 1-indexed, matching JPEG filenames
    with open(state_file, "w") as f:
        json.dump({"last_completed": page_num}, f)

def group_ocr_results(results, y_threshold=Y_THRESHOLD):
    groups = []
    current_group = []
    sorted_results = sorted(results, key=lambda r: r[0][0][1])

    for result in sorted_results:
        bbox, text, _ = result
        y_top = bbox[0][1]

        if not current_group:
            current_group.append(result)
            continue

        last_y_top = current_group[-1][0][0][1]
        if abs(y_top - last_y_top) < y_threshold:
            current_group.append(result)
        else:
            groups.append(current_group)
            current_group = [result]

    if current_group:
        groups.append(current_group)

    return groups

def is_likely_gibberish(text: str, confidence: float, source_pattern=None) -> bool:
    if len(text.strip()) < 2:
        return True
    # if the text contains source-script characters it is real content, not gibberish
    # easyOCR lowers the confidence for the whole detection when the header contains a
    # mixed prefix (e.g. "■ Q :" misread as "[Q :" or "IQ :"), but the source-script text is valid.
    if source_pattern and source_pattern.search(text):
        return False
    if confidence < OCR_CONFIDENCE_THRESHOLD:
        return True
    return False

# script patterns for languages where OCR confidence is unreliable near junk prefixes
# used to override low-confidence scores and strip leading noise before source-script characters.
# Latin-script languages don't need this — only CJK/Hangul are affected.
_SCRIPT_RE = {
    "Korean":             re.compile(r'[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]'),
    "Japanese":           re.compile(r'[\u3040-\u30FF\u31F0-\u31FF]'),
    "Simplified Chinese": re.compile(r'[\u4E00-\u9FFF\u3400-\u4DBF]'),
    "Traditional Chinese":re.compile(r'[\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF]'),
}

# a prefix is safe to strip only if it contains nothing but ASCII characters and
# unicode decorative symbols — i.e. it has no real language content.
# if it contains non-ASCII scripts (Cyrillic, Arabic, etc.) the whole line is kept
# so unexpected-language content still reaches GPT for translation.
_STRIPPABLE_PREFIX = re.compile(r'^[\x00-\x7F\u25A0-\u27BF]*$')

# fallback when source language is not in _SCRIPT_RE: strip only leading decorative symbols
_SYMBOL_STRIP = re.compile(r'^[\u25A0-\u25FF\u2600-\u26FF\u2700-\u27BF]+\s*')

def clean_for_gpt(text: str, source_lang_name: str = None) -> str:
    """
    per line: find the first source-script character and strip everything before it,
    but only if the prefix is purely ASCII/symbols (structural junk like '1Q :' or '■ Q :').
    if the prefix contains a real foreign script (e.g. Cyrillic), keep the whole line so
    GPT can translate that content too.
    falls back to stripping only decorative symbols when the source language is unknown.
    """
    pattern = _SCRIPT_RE.get(source_lang_name)
    cleaned = []
    for line in text.split("\n"):
        if pattern:
            m = pattern.search(line)
            if m and m.start() > 0 and _STRIPPABLE_PREFIX.match(line[:m.start()]):
                line = line[m.start():]
        else:
            line = _SYMBOL_STRIP.sub("", line)
        cleaned.append(line.strip())
    return "\n".join(cleaned)

def _get_retry_after(exc: openai.RateLimitError, attempt: int) -> float:
    try:
        retry_after = float(exc.response.headers.get("retry-after", 0))
        if retry_after > 0:
            return retry_after
    except Exception:
        pass
    # exponential backoff: 20s, 40s, 80s, ... with ±20% jitter
    base = 20 * (2 ** attempt)
    return base * random.uniform(0.8, 1.2)

def _translate_blocks(prompt_blocks, filtered_groups, model,
                      source_lang_name, target_lang_name, max_output_tokens):
    if not prompt_blocks:
        return []

    block_count = len(prompt_blocks)
    prompt = (
        f"Translate the following {block_count} {source_lang_name} blocks into natural and concise {target_lang_name}."
        f" You MUST return exactly {block_count} translated blocks."
        " Blocks may contain text in any language — translate all content to the target language regardless of source language."
        " Preserve line breaks within each block. Separate each translated block with [END]. Only output translations.\n\n"
        + "\n[END]\n".join(prompt_blocks)
        + "\n[END]"
    )

    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": (
                        f"You are a {source_lang_name}-to-{target_lang_name} translator. "
                        "Preserve the speaker's tone and register. Translate sound effects naturally. "
                        "Return exactly one translated block per input block, separated by [END]. "
                        "Do not merge, reorder, or omit any blocks. "
                        "Translate every block fully regardless of what language it appears to be in."
                    )},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                **({"max_tokens": max_output_tokens} if max_output_tokens else {})
            )
            raw = [b.strip() for b in response.choices[0].message.content.strip().split("[END]")]
            while raw and not raw[-1]:
                raw.pop()
            translated_blocks = raw

            if len(translated_blocks) == len(filtered_groups):
                return list(zip(filtered_groups, translated_blocks))

            # GPT truncates mid-stream when a batch approaches the output token limit,
            # producing fewer blocks than were sent. bisecting isolates the problem:
            # smaller halves are less likely to hit the ceiling, and the split recurses
            # until each block either succeeds individually or gets skipped.
            if len(prompt_blocks) == 1:
                tqdm.write(
                    f"⚠️ Single-block mismatch: GPT returned {len(translated_blocks)} block(s) "
                    f"for 1 input block — skipping: {prompt_blocks[0][:60]!r}"
                )
                return []

            tqdm.write(
                f"⚠️ Block count mismatch: sent {len(filtered_groups)}, "
                f"got {len(translated_blocks)} — bisecting and retrying"
            )
            mid = len(prompt_blocks) // 2
            left  = _translate_blocks(prompt_blocks[:mid],  filtered_groups[:mid],
                                       model, source_lang_name, target_lang_name, max_output_tokens)
            right = _translate_blocks(prompt_blocks[mid:], filtered_groups[mid:],
                                       model, source_lang_name, target_lang_name, max_output_tokens)
            result = left + right
            recovered = len(result)
            tqdm.write(f"✅ Bisection recovered {recovered}/{len(filtered_groups)} blocks")
            return result

        except openai.RateLimitError as e:
            wait = _get_retry_after(e, attempt)
            tqdm.write(f"⚠️ Rate-limited. Waiting {wait:.0f}s (attempt {attempt + 1}/5)...")
            time.sleep(wait)
        except Exception as e:
            tqdm.write(f"❌ Translation failed: {e}")
            break
    return []


def translate_page_groups(all_groups, model=ACTIVE_MODEL,
                           source_lang_name=None, target_lang_name=None,
                           max_output_tokens=None):
    prompt_blocks = []
    filtered_groups = []

    source_pattern = _SCRIPT_RE.get(source_lang_name)
    for group in all_groups:
        if all(is_likely_gibberish(text, conf, source_pattern) for _, text, conf in group):
            continue
        block_text = clean_for_gpt("\n".join(text for _, text, _ in group), source_lang_name)
        prompt_blocks.append(block_text)
        filtered_groups.append(group)

    if not prompt_blocks:
        return []

    return _translate_blocks(prompt_blocks, filtered_groups, model,
                              source_lang_name, target_lang_name, max_output_tokens)

def wrap_to_width(text, font, max_width):
    words = text.split()
    lines, current = [], ""
    for word in words:
        candidate = (current + " " + word).strip()
        if font.getbbox(candidate)[2] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]

def fit_text_in_box(text, box_w, box_h, font_path, max_size=MAX_FONT_SIZE, min_size=MIN_FONT_SIZE):
    for size in range(max_size, min_size - 1, -2):
        font = ImageFont.truetype(font_path, size)
        wrapped_lines = wrap_to_width(text, font, box_w)
        line_height = font.getbbox("A")[3] + LINE_SPACING
        total_h = line_height * len(wrapped_lines)
        if total_h <= box_h:
            return font, wrapped_lines
    # fallback: minimum size — may still clip but avoids hard crash
    font = ImageFont.truetype(font_path, min_size)
    return font, wrap_to_width(text, font, box_w)

def ocr_page(img):
    img_np = np.array(img.convert("RGB"))
    results = reader.readtext(img_np)
    if results:
        heights = sorted(abs(r[0][2][1] - r[0][0][1]) for r in results)
        median_h = heights[len(heights) // 2]
        y_threshold = max(Y_THRESHOLD, int(median_h * 1.2))
    else:
        y_threshold = Y_THRESHOLD
    return group_ocr_results(results, y_threshold=y_threshold)

def detect_box_colors(img, x0, y0, x1, y1):
    region = img.crop((
        max(0, x0 - PAD_X), max(0, y0 - PAD_Y),
        min(img.width, x1 + PAD_X), min(img.height, y1 + PAD_Y)
    ))
    pixels = np.array(region.convert("RGB")).reshape(-1, 3).tolist()
    if len(pixels) < 4:
        return (255, 255, 255), (0, 0, 0)

    def lum(p):
        return 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]

    pixels_by_lum = sorted(pixels, key=lum)
    n = len(pixels_by_lum)
    mid = n // 2
    dark_half = pixels_by_lum[:mid]
    bright_half = pixels_by_lum[mid:]

    def median_color(px_list):
        m = len(px_list) // 2
        return (
            sorted(p[0] for p in px_list)[m],
            sorted(p[1] for p in px_list)[m],
            sorted(p[2] for p in px_list)[m],
        )

    extreme = max(1, n // 8)  # darkest/brightest ~12% — pure text color, skips anti-aliased edges
    median_lum = lum(pixels_by_lum[mid])
    if median_lum >= 128:     # light background, dark text
        return median_color(bright_half), median_color(pixels_by_lum[:extreme])
    else:                     # dark background, light text
        return median_color(dark_half), median_color(pixels_by_lum[-extreme:])

def annotate_page(img, translated_groups, save_path):
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)

    for group, translated_block in translated_groups:
        if not translated_block:
            continue
        all_xs = [pt[0] for bbox, _, _ in group for pt in bbox]
        all_ys = [pt[1] for bbox, _, _ in group for pt in bbox]
        x0, y0, x1, y1 = min(all_xs), min(all_ys), max(all_xs), max(all_ys)
        box_w = (x1 - x0) + 2 * PAD_X
        box_h = (y1 - y0) + 2 * PAD_Y

        bg_color, text_color = detect_box_colors(img, x0, y0, x1, y1)
        font, wrapped_lines = fit_text_in_box(translated_block, box_w, box_h, FONT_PATH)
        draw.rectangle([x0 - PAD_X, y0 - PAD_Y, x1 + PAD_X, y1 + PAD_Y], fill=bg_color)

        line_height = font.getbbox("A")[3] + LINE_SPACING
        for i, line in enumerate(wrapped_lines):
            draw.text((x0, y0 + i * line_height), line, fill=text_color, font=font)

    img.save(save_path)
    tqdm.write(f"✅ Saved page to {save_path}")

def flush_pending(pending, pdf_path, output_dir, state_file, model,
                  source_lang_name=None, target_lang_name=None,
                  max_output_tokens=None, pbar_pages=None):
    all_groups = [g for _, groups in pending for g in groups]

    # check before translating so we can tell the difference between "API failed" and
    # "every block in this batch was filtered as gibberish" — the latter is not an error.
    source_pattern = _SCRIPT_RE.get(source_lang_name)
    had_content = any(
        not all(is_likely_gibberish(text, conf, source_pattern) for _, text, conf in g)
        for g in all_groups
    )

    translations = translate_page_groups(all_groups, model, source_lang_name, target_lang_name,
                                         max_output_tokens)

    if not translations and had_content:
        raise RuntimeError("Translation returned no results — batch failed. Aborting to preserve state.")

    translation_map = {id(g): t for g, t in translations}
    for page_num, groups in pending:
        save_path = os.path.join(output_dir, f"page_{page_num:03}.jpeg")
        img = convert_from_path(pdf_path, dpi=300, first_page=page_num, last_page=page_num)[0]
        page_pairs = [(g, translation_map[id(g)]) for g in groups if id(g) in translation_map]
        annotate_page(img, page_pairs, save_path)
        save_state(page_num, state_file)
        if pbar_pages is not None:
            pbar_pages.update(1)

def merge_images_to_pdf(image_dir, out_path):
    image_paths = sorted(Path(image_dir).glob("page_*.jpeg"))

    if not image_paths:
        print("⚠️ No images found to merge into PDF.")
        return

    first_image = Image.open(image_paths[0]).convert("RGB")
    rest_images = (Image.open(p).convert("RGB") for p in image_paths[1:])
    first_image.save(out_path, save_all=True, append_images=rest_images)
    print(f"📄 Final PDF saved to: {out_path}")



def translate_pdf(pdf_path, model=ACTIVE_MODEL, source_lang=None, target_lang="en-CA", use_gpu=True):
    if model not in APPROVED_MODELS:
        print(f"❌ Unknown model '{model}'. Choose from: {list(APPROVED_MODELS)}")
        return
    batch_char_limit = APPROVED_MODELS[model]["char_limit"] - PROMPT_OVERHEAD_CHARS
    stem = Path(pdf_path).stem
    output_dir = os.path.join("output", stem, "pages")
    state_file = os.path.join("output", stem, ".state.json")
    lang_file = os.path.join("output", stem, ".lang.json")
    final_pdf_path = os.path.join("output", stem, f"{stem}-{target_lang.upper()}.pdf")

    os.makedirs(output_dir, exist_ok=True)

    # resolve source language (user-supplied, cached, or auto-detected)
    if source_lang is not None:
        source_lang_name = lang_label(source_lang)
        save_lang_cache(lang_file, source_lang, source_lang_name, detected_by="user")
    else:
        cached = load_lang_cache(lang_file)
        if cached:
            source_lang, source_lang_name = cached
            print(f"Using cached source language: {source_lang_name} ({source_lang})")
        else:
            print("Auto-detecting source language from first page...")
            source_lang, source_lang_name = detect_source_language(pdf_path)
            save_lang_cache(lang_file, source_lang, source_lang_name)
            print(f"Detected: {source_lang_name} ({source_lang})")

    target_lang_name = target_lang
    init_reader(source_lang, use_gpu=use_gpu)

    print(f"📥 Processing: {pdf_path}")
    last_done = load_state(state_file)
    info = pdfinfo_from_path(pdf_path)
    page_count = info["Pages"]

    # OCR (local, CPU-bound) and translation+rendering (API-bound) are pipelined:
    # while the API processes one batch, the main loop keeps running OCR on the next.
    # flush_future holds the in-flight background thread; it's awaited before the next
    # batch is submitted so errors surface promptly and state is never skipped.
    pending, char_count = [], 0
    flush_future = None

    flush_kwargs = dict(
        pdf_path=pdf_path,
        output_dir=output_dir,
        state_file=state_file,
        model=model,
        source_lang_name=source_lang_name,
        target_lang_name=target_lang_name,
        max_output_tokens=APPROVED_MODELS[model].get("max_output_tokens"),
    )

    def _wait_for_flush(future):
        if future is None:
            return
        exc = future.exception()  # blocks until done
        if exc is not None:
            tqdm.write(f"⛔ {exc}")
            raise exc

    pbar_pages = tqdm(total=page_count, initial=last_done, desc="📄 Pages",
                      bar_format="{desc}: {percentage:3.0f}% {bar} {n}/{total} pages",
                      dynamic_ncols=True, position=0, colour="green")
    pbar_batch = tqdm(total=batch_char_limit,
                      bar_format="📦 Batch: {bar} {desc}",
                      dynamic_ncols=True, position=1, colour="yellow")
    pbar_batch.set_description_str(f"0/{batch_char_limit:,} chars/limit")
    flush_kwargs["pbar_pages"] = pbar_pages
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            for i in range(page_count):
                page_num = i + 1
                save_path = os.path.join(output_dir, f"page_{page_num:03}.jpeg")

                if os.path.exists(save_path):
                    if page_num > last_done:
                        save_state(page_num, state_file)  # sync stale state to match filesystem
                    continue

                if page_num <= last_done:
                    continue  # fast-path: state says done (JPEG may have been cleaned up)

                # surface errors from the background flush early, before doing more OCR work
                if flush_future is not None and flush_future.done():
                    _wait_for_flush(flush_future)
                    flush_future = None

                try:
                    images = convert_from_path(pdf_path, dpi=300, first_page=page_num, last_page=page_num)
                    img = images[0]
                    groups = ocr_page(img)
                except Exception as e:
                    tqdm.write(f"❌ OCR error on page {page_num}: {e}")
                    _wait_for_flush(flush_future)
                    return

                page_chars = sum(len("\n".join(t for _, t, _ in g)) for g in groups)
                pending.append((page_num, groups))
                char_count += page_chars
                pbar_batch.update(page_chars)
                pbar_batch.set_description_str(f"{char_count:,}/{batch_char_limit:,} chars/limit")

                if char_count >= batch_char_limit:
                    # wait for the previous flush before submitting the next one,
                    # then immediately resume OCR while the new flush runs in the background
                    _wait_for_flush(flush_future)
                    batch_snapshot = list(pending)
                    pending, char_count = [], 0
                    pbar_batch.reset(total=batch_char_limit)
                    pbar_batch.set_description_str(f"0/{batch_char_limit:,} chars/limit")
                    flush_future = executor.submit(flush_pending, batch_snapshot, **flush_kwargs)

            # drain: wait for the last background flush, then handle any remaining pages
            _wait_for_flush(flush_future)
            if pending:
                flush_pending(pending, **flush_kwargs)
    finally:
        pbar_pages.close()
        pbar_batch.close()

    merge_images_to_pdf(output_dir, final_pdf_path)
    for f in [state_file, lang_file]:
        if os.path.exists(f):
            os.remove(f)
    print("🏁 Done!")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Translate a PDF using OCR + GPT")
    parser.add_argument("pdf_path", help="Path to the input PDF")
    parser.add_argument("--model", default=ACTIVE_MODEL, choices=list(APPROVED_MODELS),
                        help=f"Translation model (default: {ACTIVE_MODEL})")
    parser.add_argument("--source-lang", default=None,
                        help="EasyOCR language code (e.g. ko, ja, ch_sim). Auto-detected if omitted.")
    parser.add_argument("--target-lang", default="en-CA",
                        help="Target language code (default: en-CA)")
    parser.add_argument("--no-gpu", action="store_true",
                        help="Disable GPU even if one is detected (forces CPU mode)")
    args = parser.parse_args()
    translate_pdf(args.pdf_path, model=args.model,
                  source_lang=args.source_lang, target_lang=args.target_lang,
                  use_gpu=not args.no_gpu)

if __name__ == "__main__":
    main()
