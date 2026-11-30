# ocrpipe

Local OCR for scanned Hungarian documents. The pipeline turns PDFs and page
photos into Markdown, applies a deterministic Hungarian guard layer, and
produces a flag file plus image crops for the words a human or vision model
should check. It is built for archive material and typewritten reports:
historical orthography, accents that scanners drop, and numbers that must not
change by accident.

Everything runs on your machine. No document leaves it.

## Design

Three stages, each with a narrow contract:

1. **OCR.** A local llama.cpp server serves a vision model (Surya 2.5 by
   default). Pages are rendered at 384 DPI, ink-trimmed, and optionally split
   at the gutter of a two-page spread. The `lit` backend (OCRia-nano or
   Tesseract) is available when throughput matters more than accuracy.
2. **Guards.** Each OCR line is passed through deterministic rules:
   digit-lock (a token containing a digit is never rewritten), `l`/`1`
   confusion repair, and minimum-cost Hungarian accent restoration gated by
   `hunspell`. Every change and every suspicious token is recorded with its
   line index in `PREFIX.flags.json`.
3. **Review.** `ocrpipe.regions` cuts one crop per flag plus low-confidence
   clusters and page margins. A human or a vision reader writes
   `answers.json`; `ocrpipe.vision_merge` applies answers only if the original
   text is present and the corrected line still passes the digit guard.

The vision stage is deliberately not automatic. It is a review surface with a
strict merge contract, not a second OCR pass.

The engineering history, including the models and approaches that were tried
and rejected, is in [HISTORY.md](HISTORY.md).

## Requirements

- Python 3.10 or newer.
- [Poppler](https://poppler.freedesktop.org/) (`pdftoppm`, `pdfinfo`) for PDF
  rendering.
- `hunspell` and a Hungarian dictionary (`hunspell-hu`) for the accent gate.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) with multimodal support,
  for the local model server.
- The default model: **Surya OCR 2.5 GGUF** from
  [datalab-to/surya-ocr-2.5-gguf](https://huggingface.co/datalab-to/surya-ocr-2.5-gguf)
  (OpenRAIL license). The weights are downloaded by `scripts/fetch-surya.sh`;
  they are not bundled.
- Optional: the `lit` CLI (`liteparse`) for the OCRia-nano and Tesseract
  backends. Tesseract needs the `hun` language pack.

## Install

System packages (Debian/Ubuntu names):

```sh
sudo apt-get install -y python3-venv poppler-utils hunspell hunspell-hu
```

Python package:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
```

For development:

```sh
pip install -e ".[test]"
pytest
```

Get the model weights (about 850 MB, into `models/surya/`, git-ignored):

```sh
./scripts/fetch-surya.sh
```

Build llama.cpp. Any recent build with multimodal support works; a CPU build
needs no flags, a GPU build adds `-DGGML_VULKAN=ON` (AMD/Intel) or
`-DGGML_CUDA=ON` (NVIDIA):

```sh
git clone https://github.com/ggml-org/llama.cpp ~/src/llama.cpp
cmake -S ~/src/llama.cpp -B ~/src/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/src/llama.cpp/build -j
export LLAMA_SERVER=~/src/llama.cpp/build/bin/llama-server
```

Prebuilt binaries are published on the llama.cpp releases page. Put
`llama-server` on `PATH` or point `LLAMA_SERVER` at it.

## Serve the model

The default backend speaks the OpenAI chat-completions API on
`http://127.0.0.1:8892/v1`. Start it in its own terminal:

```sh
./scripts/serve-surya.sh
```

On a CPU-only machine use `NGL=0 ./scripts/serve-surya.sh`. The script accepts
`LLAMA_SERVER`, `LLAMA_LIB_DIR`, `SURYA_MODEL_DIR`, `PORT`, `NGL` and `CTX`.
Use `LLAMA_LIB_DIR` when your llama.cpp install keeps its shared libraries
outside the server binary's runpath. Check readiness with:

```sh
curl -sf http://127.0.0.1:8892/health
```

Point the client elsewhere with `--surya-url` or `OCRPIPE_SURYA_URL`. The
client checks `/health` first and fails with an actionable message instead of
silently falling back to another engine.

## Quickstart

The sample scans are not stored in the repository. Fetch them into
`samples/local/` first (about 40 MB of source downloads):

```sh
./samples/fetch.sh
```

Generated reference outputs for the same files are in
[`samples/reference/`](samples/reference/README.md). They are the unedited
default-pipeline output, useful as a baseline and a regression fixture, not as
verified transcripts.

Then run the stages:

```sh
# 1. OCR + guards -> out/sample.md + out/sample.flags.json
python -m ocrpipe.cli samples/local/hu_1906_vari_classica_philologia_pp13-15.pdf \
    --out out/sample

# 2. crops for every flag, low-confidence cluster, and margin band
python -m ocrpipe.regions samples/local/hu_1906_vari_classica_philologia_pp13-15.pdf \
    --flags out/sample.flags.json --out out/crops

# 3. a reader fills in answers.json, then merge them back
python -m ocrpipe.vision_merge out/sample.md \
    --answers out/answers.json --out out/sample.vision.md
```

`answers.json` is a list of objects:

```json
[
  {"line": 12, "original": "vizsgálat", "corrected": "vizsgálat"},
  {"line": 40, "original": "tala", "corrected": "talaj"}
]
```

`corrected == original` means "checked, no change". The merge keeps the
original line and logs a rejection when the answer cannot be applied safely.

## Command reference

```text
python -m ocrpipe.cli INPUT.(pdf|png|jpg) --out PREFIX
    [--ocr-backend surya|ocria-nano|tesseract]
    [--surya-url URL] [--surya-dpi N]
    [--surya-mode full|blocks] [--surya-split auto|off]
    [--surya-rotate auto|0|90|180|270]

python -m ocrpipe.regions INPUT --flags PREFIX.flags.json --out CROPS_DIR
python -m ocrpipe.vision_merge PREFIX.md --answers A.json --out PREFIX.vision.md
```

Outputs:

- `PREFIX.md`: guarded text, page boundaries marked with `\n\n-----\n\n`.
- `PREFIX.flags.json`: engine, timing, every change and flag with its line.
- `CROPS_DIR/regions.json`: crop manifest with token, line text, and bounding
  boxes; `CROPS_DIR/region_NNNN.png` files next to it.

## Evaluation

The repository ships the metric used to compare engines and guard settings:
folded and accent-sensitive token F1 against a verified transcript, plus
numeric-run recall and precision and digit-character deltas. A transcript is a
Markdown file with `## Page title` headings; only section headings that look
like document content are scored.

Add a verified transcript next to a PDF, then compare raw OCR, guarded text,
and reviewed text with your own script. The important rule is that the
transcript is written by a human or checked against the image. Do not use an
OCR engine to produce the ground truth you then score that engine against.

## Guarantees

- A non-review stage never adds, removes, or changes a digit. Digit changes
  can only come from a review answer, and the merge rejects an answer that
  breaks the ordered digit-run sequence.
- Every guard decision is recorded with a line index. The text and the flag
  file describe the same lines.
- A missing model server is an error, not a silent downgrade.
- The review stage never edits the source document; crops are derived images.

## Limits

- Hungarian is the first-class language. The accent gate needs a Hungarian
  hunspell dictionary; other languages need their own dictionary and tuning.
- Handwriting, stamps, and marginalia are hard. The crop workflow exists so a
  human can read them, not so the model can guess.
- Tables, multi-column layouts, and engineering drawings are only partially
  reconstructed.
- OCR quality depends on scan quality and on the model you serve. Check
  numbers against the image before publishing a transcript.

## Samples and licenses

The code is MIT licensed; see [`LICENSE`](LICENSE). The sample documents are
public-domain sources, not bundled files; [`samples/fetch.sh`](samples/fetch.sh)
downloads them and [`samples/ATTRIBUTION.md`](samples/ATTRIBUTION.md) records
the source URLs and page ranges. The Surya model weights are published by
Datalab under the OpenRAIL license and are downloaded separately. Hunspell
dictionaries and Poppler are not bundled and keep their own licenses.

## Contributing

Issues and pull requests are welcome. Please include a minimal reproducible
sample (a page image or PDF excerpt you have the right to share), the exact
command, and the observed versus expected text. Do not attach personal or
restricted archive material.
