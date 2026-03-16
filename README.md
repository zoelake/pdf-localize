# pdf-localize

Localizes scanned PDFs into a target language. Original text is detected with OCR, translated, and rendered back onto the source image in place, preserving the original layout and design. The result is a newly generated PDF with translated text.

Requires an [OpenAI API key](https://platform.openai.com/api-keys). Translation is billed per use at standard OpenAI rates.

## Background

This project started with a practical problem. I had a foreign-language art book that I couldn't find an English edition of anywhere: no purchase option and no scans online. At nearly 800 pages, translating it manually with tools like Google Translate's camera wasn't practical. The translations didn't persist, and more importantly, the text needed to stay alongside the illustrations it was describing.

Rather than search for a general-purpose tool, I built a small pipeline tailored to this specific scenario: scanned pages where sparse, clearly printed text sits next to the images it annotates. The goal was to produce something closer to a localized page: translated text rendered back into the original layout rather than a detached text export.

Because of that design, the system works best on image-heavy pages with large, clearly printed text. It is not intended as a universal PDF translator and will not perform well on dense paragraph layouts.

## Setup

### 1. Install dependencies

```bash
pip install openai easyocr pdf2image pillow python-dotenv numpy tqdm
```

`pdf2image` requires [Poppler](https://poppler.freedesktop.org/):
- macOS: `brew install poppler`
- Ubuntu: `sudo apt install poppler-utils`

### 2. Add your OpenAI API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
```

## Usage

```bash
python pdf_localize.py <pdf_path> [--model MODEL] [--source-lang LANG] [--target-lang LANG] [--no-gpu]
```

| Argument | Default | Description |
|---|---|---|
| `pdf_path` | *(required)* | Path to the input PDF |
| `--model` | `gpt-4o` | Translation model (see below) |
| `--source-lang` | *(auto-detected)* | EasyOCR language code (e.g. `ko`, `ja`, `ch_sim`) |
| `--target-lang` | `en-CA` | Target language code (e.g. `en-CA`, `fr-FR`, `de`) |
| `--no-gpu` | *(off)* | Force CPU mode |

```bash
# Auto-detect source language, translate to English
python pdf_localize.py my-manga.pdf

# Specify source language and model
python pdf_localize.py my-manga.pdf --source-lang ko --model o3
```

The input PDF can be anywhere on your system — just pass the path. The translated PDF is saved to `output/<filename>/<filename>-<TARGET-LANG>.pdf`.

Progress is saved to `.state.json` after each page. Re-running the same command resumes from the last processed page.

## Models
The pipeline uses OpenAI models for translation.

| Model | Notes |
|---|---|
| `gpt-4o` | Default. Best balance of translation quality and cost. |
| `gpt-4-turbo` | Slightly older model with similar behaviour. |
| `o3` | Handles difficult passages more reliably but is slower. |

You can override the default model using the `--model` flag or by editing `ACTIVE_MODEL` in the script.

## Limitations

- **Raster output** — the final PDF is image-based and does not contain a selectable text layer
- **Stylised or handwritten text** — EasyOCR struggles with decorative fonts, manga sound effects, and handwriting
- **Complex layouts** — columns, overlapping text, or text on non-horizontal paths may group or render incorrectly
- **Language support** — bounded by what EasyOCR supports; see the [EasyOCR supported languages list](https://www.jaided.ai/easyocr/)

## How it works

1. **Language detection** — GPT-4o identifies the source language from the first page and saves it to `.lang.json` — subsequent runs skip this step.
2. **OCR** — EasyOCR extracts text bounding boxes and confidence scores from each page at 300 DPI.
3. **Grouping & filtering** — Nearby detections are merged into logical blocks; low-confidence detections are discarded.
4. **Batched translation** — OCR blocks are accumulated across multiple pages and sent to OpenAI in a single request per batch. Batching keeps API costs down, provides broader context for consistent translations (especially useful for sparse documents), and overlaps OCR of upcoming pages with the OpenAI round-trip in a background thread. Mismatched responses are automatically bisected and retried. If a rate limit is hit, the script pauses and retries automatically up to 5 times with exponential backoff.
5. **Annotation** — Background and text colours are sampled directly from each source region, so translated text blends naturally whether the original has a light or dark background.
6. **Output** — Annotated pages are saved as JPEGs and merged into a final PDF.
