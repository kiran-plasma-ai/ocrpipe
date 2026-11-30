"""Region extraction: OCR flags + omission zones -> image crops.

    python -m ocrpipe.regions INPUT --flags PREFIX.flags.json --out crops/
"""
from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path

LOW_CONF = 0.85          # char confidence below this -> suspicious cluster
BANDS = ("left", "right", "top", "bottom")   # margin bands per page
BAND_FRac = {"left": 0.12, "right": 0.88, "top": 0.10, "bottom": 0.92}
PAD_PT = 6               # crop padding in points


@dataclass
class Region:
    id: int
    page: int
    kind: str            # flag | low_conf | band:<name>
    png: str
    token: str | None = None
    line_text: str | None = None
    token_bbox: list[float] | None = None   # pt: x0 y0 x1 y1
    line_bbox: list[float] | None = None
    band: str | None = None


def _lit_json(src: Path, tmp: Path) -> dict:
    out = tmp / "doc.json"
    r = subprocess.run(["lit", "parse", str(src), "--format", "json", "-o", str(out)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"lit parse failed: {r.stderr}")
    return json.loads(out.read_text(encoding="utf-8"))


def _lit_screenshots(src: Path, tmp: Path) -> dict[int, Path]:
    shot_dir = tmp / "shots"
    r = subprocess.run(["lit", "screenshot", str(src), "-o", str(shot_dir)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"lit screenshot failed: {r.stderr}")
    out = {}
    for p in shot_dir.glob("*.png"):
        try:
            out[int(p.stem.rsplit("_", 1)[1])] = p
        except (ValueError, IndexError):
            continue  # not a page_<n>.png artifact
    return out


def cluster_lines(items: list[dict]) -> list[dict]:
    """Group char items into lines by y-overlap. Items need text/x/y/width/height."""
    if not items:
        return []
    heights = sorted(i["height"] for i in items)
    tol = max(2.0, 0.8 * heights[len(heights) // 2])
    rows: list[list[dict]] = []
    for it in sorted(items, key=lambda i: (round(i["y"] / tol), i["x"])):
        placed = False
        for row in rows:
            ry = sum(c["y"] for c in row) / len(row)  # running mean beats
            if abs(it["y"] - ry) <= tol:              # baseline drift (rev. 5)
                row.append(it)
                placed = True
                break
        if not placed:
            rows.append([it])
    lines = []
    for row in rows:
        row.sort(key=lambda i: i["x"])
        text = "".join(i["text"] for i in row)
        x0 = min(i["x"] for i in row)
        y0 = min(i["y"] for i in row)
        x1 = max(i["x"] + i["width"] for i in row)
        y1 = max(i["y"] + i["height"] for i in row)
        conf = min(i.get("confidence", 1.0) for i in row)
        lines.append({"chars": row, "text": text, "bbox": [x0, y0, x1, y1], "conf": conf})
    lines.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
    return lines


def _token_span(line: dict, token: str, start: int = 0) -> tuple[list[float], int] | None:
    """BBox of token's chars inside a line + flat end offset (case/punct
    tolerant). `start` resumes the search for repeated tokens."""
    core = re.sub(r"[^\wÀ-ɏ]", "", token).casefold()
    if not core:
        return None
    chars = line["chars"]
    # build flat alnum string + flat->char index map per CHARACTER (items may
    # be multi-char or casefold-expanding, e.g. ß -> ss); non-alnum chars
    # within an item are skipped individually, not the whole item
    flat_parts: list[str] = []
    idx_map: list[int] = []
    for ci, c in enumerate(chars):
        for ch in c["text"].casefold():
            if re.match(r"[\wÀ-ɏ]", ch, re.UNICODE):
                flat_parts.append(ch)
                idx_map.append(ci)
    flat = "".join(flat_parts)
    pos = flat.find(core, start)
    if pos < 0:
        return None
    span_chars = [chars[i] for i in idx_map[pos: pos + len(core)]]
    return ([min(c["x"] for c in span_chars), line["bbox"][1],
             max(c["x"] + c["width"] for c in span_chars), line["bbox"][3]],
            pos + len(core))


def _crop(png: Path, bbox_pt: list[float], scale: float, out: Path, pad: float = PAD_PT):
    from PIL import Image
    with Image.open(png) as im:
        x0, y0, x1, y1 = [v * scale for v in bbox_pt]
        x0 = max(0, x0 - pad * scale)
        y0 = max(0, y0 - pad * scale)
        x1 = min(im.width, x1 + pad * scale)
        y1 = min(im.height, y1 + pad * scale)
        im.crop((int(x0), int(y0), int(x1), int(y1))).save(out)


def extract_regions(src: Path, flags: list[dict], outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    td_ctx = tempfile.TemporaryDirectory()  # alive until crops are written
    tmp = Path(td_ctx.name)
    try:
        doc = _lit_json(src, tmp)
        shots = _lit_screenshots(src, tmp)
        pages = {}
        for p in doc["pages"]:
            pn = p["page"]
            if pn not in shots:
                continue
            from PIL import Image
            with Image.open(shots[pn]) as im:
                px = im.size
            scale = px[0] / p["width"]
            pages[pn] = {"lines": cluster_lines(p.get("text_items", [])),
                         "shot": shots[pn], "scale": scale,
                         "pt": (p["width"], p["height"])}
        _extract_from_pages(src, pages, flags, outdir)
    finally:
        td_ctx.cleanup()
    return json.loads((outdir / "regions.json").read_text(encoding="utf-8"))


def _map_flags(all_lines: list, flags: list[dict]) -> list[tuple | None]:
    """Map flags to (line_ref, span): unique match, or per-token occurrence
    index for repeats (the nth flag carrying token T maps to the nth
    occurrence of T — fixes first-match mis-crops without any cross-token
    ordering assumptions; markdown and JSON line orders are not identical).
    """
    out: list[tuple | None] = []
    seen: dict[str, int] = {}
    for f in flags:
        token = f.get("token", "")
        cands = [(k, r[0]) for k, (_, _, l) in enumerate(all_lines)
                 if (r := _token_span(l, token)) is not None]
        if not cands:
            out.append(None)
            continue
        n = seen.get(token, 0)
        seen[token] = n + 1
        k, span = cands[n] if n < len(cands) else cands[0]
        out.append((all_lines[k], span))
    return out


def _extract_from_pages(src: Path, pages: dict, flags: list[dict], outdir: Path) -> None:

    regions: list[Region] = []
    misses: list[dict] = []
    counter = 0

    def save(pn: int, kind: str, bbox_pt: list[float], **kw) -> Region:
        nonlocal counter
        counter += 1
        name = f"region_{counter:04d}.png"
        _crop(pages[pn]["shot"], bbox_pt, pages[pn]["scale"], outdir / name)
        reg = Region(id=counter, page=pn, kind=kind, png=name, **kw)
        regions.append(reg)
        return reg

    # (a) flag regions (streaming cursor: flags arrive in reading order,
    # repeated tokens map to successive occurrences)
    all_lines = [(pn, li, l) for pn in sorted(pages) for li, l in enumerate(pages[pn]["lines"])]
    for f, found in zip(flags, _map_flags(all_lines, flags)):
        if found is None:
            misses.append(f)
            continue
        (pn, li, l), span = found
        save(pn, "flag", l["bbox"], token=f.get("token", ""), line_text=l["text"],
             token_bbox=span, line_bbox=l["bbox"])

    # (b) low-confidence clusters per page
    for pn in sorted(pages):
        chars = [c for li, l in enumerate(pages[pn]["lines"]) for c in l["chars"]
                 if c.get("confidence", 1.0) < LOW_CONF]
        # group contiguous-by-proximity (simple: cluster by x-gap within 30pt, same line)
        by_line: dict[int, list[dict]] = {}
        for c in chars:
            key = round(c["y"] / 8)
            by_line.setdefault(key, []).append(c)
        for key in sorted(by_line):
            grp = sorted(by_line[key], key=lambda c: c["x"])
            cur = [grp[0]]
            for c in grp[1:]:
                if c["x"] - (cur[-1]["x"] + cur[-1]["width"]) < 30:
                    cur.append(c)
                else:
                    _flush_cluster(pn, cur, save)
                    cur = [c]
            _flush_cluster(pn, cur, save)

    # (c) margin bands on every page (marginalia/stamps may leave no text)
    for pn in sorted(pages):
        w, h = pages[pn]["pt"]
        bands = {
            "left": [0, 0, w * BAND_FRac["left"], h],
            "right": [w * BAND_FRac["right"], 0, w, h],
            "top": [0, 0, w, h * BAND_FRac["top"]],
            "bottom": [0, h * BAND_FRac["bottom"], w, h],
        }
        for name, bb in bands.items():
            save(pn, f"band:{name}", bb, band=name)

    manifest = {"source": str(src), "outdir": str(outdir),
                "regions": [asdict(r) for r in regions], "misses": misses}
    (outdir / "regions.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def _flush_cluster(pn: int, chars: list[dict], save) -> None:
    bb = [min(c["x"] for c in chars), min(c["y"] for c in chars),
          max(c["x"] + c["width"] for c in chars), max(c["y"] + c["height"] for c in chars)]
    save(pn, "low_conf", bb)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="regions")
    ap.add_argument("input", type=Path)
    ap.add_argument("--flags", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    flags = json.loads(args.flags.read_text(encoding="utf-8")).get("flags", [])
    m = extract_regions(args.input, flags, args.out)
    print(f"regions={len(m['regions'])} misses={len(m['misses'])} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
