"""Surya 2.5 OCR backend: one full-page VLM call per page on a local llama-server.

Replaces the `lit parse` OCR stage. Request shape mirrors the surya-ocr
package's llama.cpp path: the model's training-time prompt, images scaled to
its window by `scale_to_fit`, greedy decoding. Output is text-only, so the
guard layer and its digit-lock contract downstream are unchanged.

Two page-extraction steps run before the model sees a page, both measured on
the project corpus: `trim_ink` drops the scan's white frame (spread scans sit
in the top half of a portrait page, so the frame was eating the pixel budget),
and `split_spread` cuts a two-page spread at its gutter and OCRs each page
separately. Default render DPI is 384: single pages then hit the model's
6.2 MP ceiling, spread halves stay under it.
"""
from __future__ import annotations

import base64
import io
import json
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

DEFAULT_URL = "http://127.0.0.1:8892/v1"
MODEL = "surya-2.5"
PROMPT = (
    "OCR this image to HTML. Each block is a div with data-label and data-bbox "
    "(x0 y0 x1 y1, normalized 0-1000)."
)
LAYOUT_PROMPT = (
    "Output the layout of this image as JSON. Each entry is a dict with "
    '"label", "bbox", and "count" fields. Bbox is x0 y0 x1 y1, normalized 0-1000.'
)
BLOCK_PROMPT = "OCR this block image to HTML."
SKIP_BLOCK_LABELS = {"Figure", "Image", "Diagram", "Blank-Page"}
DEFAULT_DPI = 384
MAX_TOKENS = 12288
PAGE_SEPARATOR = "\n\n-----\n\n"

BLOCK_TAGS = {
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "table",
    "ul", "ol", "pre", "blockquote", "section", "article", "header", "footer",
}
END_MARKERS = ("<|im_end!>", "<|im_end|>", "<|endoftext|>")


class SuryaError(RuntimeError):
    pass


def health_url(url: str) -> str:
    base = url.rsplit("/v1", 1)[0] if url.rstrip("/").endswith("/v1") else url
    return base.rstrip("/") + "/health"


def check_server(url: str = DEFAULT_URL, timeout: float = 5.0) -> None:
    """Raise with an actionable message when the local server is down."""
    try:
        with urllib.request.urlopen(health_url(url), timeout=timeout) as r:
            if r.status == 200:
                return
    except (urllib.error.URLError, OSError) as exc:
        raise SuryaError(
            f"Surya server is not reachable at {url} ({exc}). "
            "Start it with `systemctl --user start llama-server-surya` "
            "(first start ~10 s), or pass --ocr-backend ocria-nano."
        ) from exc
    raise SuryaError(f"Surya server at {url} answered {r.status}")


def scale_to_fit(img: Image.Image, max_size=(3072, 2048), min_size=(1792, 28),
                 grid: int = 28) -> Image.Image:
    """The model's documented window: fit inside max_size on a 28-px grid."""
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    ar = w / h
    px = w * h
    maxp = max_size[0] * max_size[1]
    minp = min_size[0] * min_size[1]
    s = 1.0
    if px > maxp:
        s = (maxp / px) ** 0.5
    elif px < minp:
        s = (minp / px) ** 0.5
    wb, hb = max(1, round(w * s / grid)), max(1, round(h * s / grid))
    while wb * hb * grid * grid > maxp:
        if wb == 1 and hb == 1:
            break
        if wb == 1:
            hb -= 1
            continue
        if hb == 1:
            wb -= 1
            continue
        wl = abs(((wb - 1) / hb) - ar)
        hl = abs((wb / (hb - 1)) - ar)
        if wl < hl:
            wb -= 1
        else:
            hb -= 1
    nw, nh = wb * grid, hb * grid
    return img if (nw, nh) == (w, h) else img.resize((nw, nh), Image.Resampling.LANCZOS)


class _TextExtractor(HTMLParser):
    """Plain text from the page HTML.

    Drops `img-desc` paragraphs: those are the model's prose descriptions of
    pictures, not document text. Keeps `img-text` (text inside an image) and
    table cells.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip_depth = 0
        self.stack: list[bool] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        skip = "img-desc" in (a.get("class") or "")
        if tag in BLOCK_TAGS or tag == "br":
            self.out.append("\n")
        if tag in ("td", "th"):
            self.out.append(" ")
        if tag == "img":
            return
        self.stack.append(skip)
        if skip:
            self.skip_depth += 1

    def handle_endtag(self, tag):
        if self.stack:
            if self.stack.pop():
                self.skip_depth -= 1
        if tag in BLOCK_TAGS:
            self.out.append("\n")

    def handle_data(self, data):
        if self.skip_depth == 0:
            self.out.append(data)

    def text(self) -> str:
        raw = "".join(self.out).replace("\xa0", " ")
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r" *\n *", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def html_to_text(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    return p.text()


def _strip_end_markers(text: str) -> str:
    stripped = text.rstrip()
    for marker in END_MARKERS:
        if stripped.endswith(marker):
            return stripped[: -len(marker)].rstrip()
    return text


def trim_ink(img: Image.Image, threshold: int = 235, pad_frac: float = 0.01) -> Image.Image:
    """Crop to the ink bounding box; scans put the page in a white frame.

    Spread scans in this corpus occupy only the top half of a portrait page,
    so the frame is not cosmetic: the model window is pixel-budgeted, and the
    blank margin was spending most of it.
    """
    g = img.convert("L")
    mask = g.point(lambda v: 255 if v < threshold else 0)
    bbox = mask.getbbox()
    if not bbox:
        return img
    x0, y0, x1, y1 = bbox
    pad = int(round(max(img.size) * pad_frac))
    return img.crop((max(0, x0 - pad), max(0, y0 - pad),
                     min(img.size[0], x1 + pad), min(img.size[1], y1 + pad)))


def split_spread(img: Image.Image, min_aspect: float = 1.3) -> list[Image.Image]:
    """Split a two-page spread at its gutter; return [img] when unsure.

    Splitting is only taken when the page is clearly wider than tall AND a
    near-empty vertical band exists in the central 20%. A single landscape
    page (wide table, drawing) has ink across its middle and is left whole.
    """
    w, h = img.size
    if h <= 0 or w / h < min_aspect:
        return [img]
    cols, rows = 400, 400
    small = img.convert("L").resize((cols, rows))
    px = small.load()
    col_ink = [sum(1 for y in range(rows) if px[x, y] < 160) for x in range(cols)]
    total_ink = sum(col_ink)
    if total_ink == 0:
        return [img]
    lo, hi = int(cols * 0.40), int(cols * 0.60)
    gut = min(range(lo, hi), key=lambda x: col_ink[x])
    left_ink = sum(col_ink[:gut])
    right_ink = sum(col_ink[gut + 1:])
    if col_ink[gut] > 0.01 * total_ink / cols * 4:  # gutter must be near-empty
        return [img]
    if min(left_ink, right_ink) < 0.05 * total_ink:  # both pages must carry ink
        return [img]
    cut = round(gut / cols * w)
    return [img.crop((0, 0, cut, h)), img.crop((cut, 0, w, h))]


def _row_profile_variance(img: Image.Image, rows: int = 300, cols: int = 300) -> float:
    """Variance of the horizontal ink profile: text lines make sharp peaks,
    sideways text makes a flat profile."""
    g = img.convert("L").resize((cols, rows))
    px = g.load()
    sums = [sum(1 for x in range(cols) if px[x, y] < 160) for y in range(rows)]
    mean = sum(sums) / rows
    return sum((v - mean) ** 2 for v in sums) / rows


def _osd_rotation(img: Image.Image) -> tuple[int, float]:
    """Tesseract OSD for 180-degree detection, which the profile cannot see.
    Returns (degrees, confidence); (0, 0.0) when tesseract or its osd data is
    unavailable."""
    import shutil
    import tempfile

    if not shutil.which("tesseract"):
        return 0, 0.0
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as fh:
        img.save(fh.name)
        try:
            r = subprocess.run(["tesseract", fh.name, "-", "--psm", "0"],
                               capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return 0, 0.0
    deg = re.search(r"Orientation in degrees:\s*(\d+)", r.stdout)
    conf = re.search(r"Orientation confidence:\s*([\d.]+)", r.stdout)
    if not deg:
        return 0, 0.0
    return int(deg.group(1)) % 360, float(conf.group(1)) if conf else 0.0


def _text_like(img: Image.Image, rows: int = 300, cols: int = 300) -> bool:
    """True when the page has at least 8 inked row-bands separated by gaps.

    Used only to gate 180-degree rotation: OSD fires on drawings too, and a
    wrong 180 turns a readable page into its inverse. Line structure (many
    short runs of inked rows with blank gaps) is what separates a text page
    from a plate.
    """
    g = img.convert("L").resize((cols, rows))
    px = g.load()
    runs = gaps = 0
    prev = False
    for y in range(rows):
        frac = sum(1 for x in range(cols) if px[x, y] < 160) / cols
        cur = frac >= 0.02
        if cur and not prev:
            runs += 1
        if not cur and prev:
            gaps += 1
        prev = cur
    return runs >= 8 and gaps >= 4


def detect_rotation(img: Image.Image, ratio: float = 2.0) -> int:
    """Clockwise degrees the page must be turned to be upright (0/90/180/270).

    The row profile separates upright from sideways text but cannot tell 90
    from 270 (both are 180-degree flips of each other), and it fires on
    drawings. So the profile only *proposes* sideways; the direction must be
    confirmed by OSD. 180 is invisible to any projection and needs OSD at high
    confidence plus a text-like page. Every uncertain case returns 0: a wrong
    rotation is much worse than a missed one.
    """
    s0 = _row_profile_variance(img)
    s_side = _row_profile_variance(img.rotate(90, expand=True))
    deg, conf = _osd_rotation(img)
    if deg in (90, 270) and conf >= 2.0:
        return deg
    if s0 > 0 and s_side >= ratio * s0 and deg in (90, 270):
        return deg
    if deg == 180 and conf >= 4.0 and _text_like(img):
        return 180
    return 0


def apply_rotation(img: Image.Image, degrees: int) -> Image.Image:
    if degrees == 0:
        return img
    # PIL rotates counter-clockwise; degrees is the clockwise turn needed
    return img.rotate(-degrees, expand=True)


def parse_layout(text: str) -> list[dict]:
    """Layout JSON from the model; tolerate code fences and trailing prose."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    start, end = t.find("["), t.rfind("]")
    if start == -1 or end <= start:
        raise SuryaError("layout reply has no JSON array")
    blocks = json.loads(t[start:end + 1])
    out = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        bbox = str(b.get("bbox", "")).split()
        if len(bbox) != 4:
            continue
        try:
            xy = [float(v) for v in bbox]
        except ValueError:
            continue
        out.append({"label": str(b.get("label", "")), "bbox": xy})
    return out


def _post_chat(img: Image.Image, prompt: str, url: str, max_tokens: int,
               timeout: float) -> str:
    img = scale_to_fit(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode()
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.loads(r.read())
    return _strip_end_markers(j["choices"][0]["message"]["content"])


def _ocr_page(img: Image.Image, url: str, timeout: float) -> str:
    return _post_chat(img, PROMPT, url, MAX_TOKENS, timeout)


def crop_bbox(img: Image.Image, bbox: list[float], pad: int = 4) -> Image.Image:
    """Crop a normalized 0-1000 bbox from the page image."""
    w, h = img.size
    x0, y0, x1, y1 = bbox
    box = (max(0, int(x0 / 1000 * w) - pad), max(0, int(y0 / 1000 * h) - pad),
           min(w, int(x1 / 1000 * w) + pad), min(h, int(y1 / 1000 * h) + pad))
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return img.crop((0, 0, 1, 1))
    return img.crop(box)


def sort_blocks(blocks: list[dict]) -> list[dict]:
    """Reading order: rows top-to-bottom (1.5% band), left-to-right inside a row."""
    def key(b):
        x0, y0, x1, y1 = b["bbox"]
        return ((y0 + y1) / 2, (x0 + x1) / 2)

    rows: list[list[dict]] = []
    for b in sorted(blocks, key=key):
        yc = key(b)[0]
        if rows and abs(yc - key(rows[-1][-1])[0]) <= 15:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [b for row in rows for b in sorted(row, key=lambda b: key(b)[1])]


def _page_files(inp: Path, dpi: int, workdir: Path) -> list[Path]:
    if inp.suffix.lower() != ".pdf":
        return [inp]
    r = subprocess.run(
        ["pdftoppm", "-r", str(dpi), "-png", str(inp), str(workdir / "p")],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise SuryaError(f"pdftoppm failed:\n{r.stderr.strip()}")
    files = list(workdir.glob("p-*.png"))
    if not files:
        raise SuryaError(f"pdftoppm produced no pages for {inp}")
    return sorted(files, key=lambda p: int(re.search(r"p-(\d+)\.png$", p.name).group(1)))


def _prepare(fp: Path, log=None, rotate: int | None = None) -> tuple[Image.Image, int]:
    with Image.open(fp) as im:
        page = trim_ink(im.convert("RGB"))
    deg = detect_rotation(page) if rotate is None else rotate
    if deg:
        page = apply_rotation(page, deg)
        if log:
            log(f"rotated page by {deg} deg")
    return page, deg


def _blocks_text(page: Image.Image, url: str, timeout: float) -> str:
    try:
        layout = parse_layout(_post_chat(page, LAYOUT_PROMPT, url, 8192, timeout))
    except (SuryaError, json.JSONDecodeError):
        return html_to_text(_ocr_page(page, url, timeout))
    parts = []
    for b in sort_blocks(layout):
        if b["label"] in SKIP_BLOCK_LABELS:
            continue
        crop = crop_bbox(page, b["bbox"])
        if crop.size == (1, 1):
            continue
        parts.append(html_to_text(_post_chat(crop, BLOCK_PROMPT, url, MAX_TOKENS, timeout)))
    return "\n\n".join(p for p in parts if p)


def parse(inp: str | Path, url: str = DEFAULT_URL, dpi: int = DEFAULT_DPI,
          timeout: float = 1800.0, log=None, mode: str = "full",
          split: bool = False, rotate: int | None = None) -> str:
    """OCR a PDF or image file into page-separated text.

    mode="full" is one VLM call per page; mode="blocks" runs the layout prompt
    and then one call per block (bbox-driven reading order, per-block
    resolution). split is off by default: measured on the corpus it helps one
    spread document (+1.8 pp) and hurts another (-2.7 pp, mean -0.3 pp), so it
    is opt-in for batches known to be spreads.
    """
    if mode not in ("full", "blocks"):
        raise ValueError(f"unknown mode: {mode}")
    inp = Path(inp)
    check_server(url)
    pages: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        files = _page_files(inp, dpi, Path(td))
        for i, fp in enumerate(files, 1):
            page, _deg = _prepare(fp, log, rotate)
            halves = split_spread(page) if split else [page]
            for j, half in enumerate(halves, 1):
                if mode == "blocks":
                    pages.append(_blocks_text(half, url, timeout))
                else:
                    pages.append(html_to_text(_ocr_page(half, url, timeout)))
                if log and len(halves) > 1:
                    log(f"page {i}/{len(files)} spread half {j}/{len(halves)}")
            if log:
                log(f"page {i}/{len(files)}")
    return PAGE_SEPARATOR.join(pages)
