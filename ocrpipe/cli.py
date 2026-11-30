"""CLI: OCR (Surya 2.5 by default), apply guards, emit guarded markdown + flags.json.

Usage:
    python -m ocrpipe.cli INPUT.(pdf|jpg|png) --out PREFIX

OCR engines: `surya` (local llama-server, 4-7 s/page, measured +18 pp token-F1
over the previous engine), `ocria-nano` and `tesseract` (the `lit parse` path).
"""
from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from . import surya
from .dict_hu import HuDict
from .guards import guard_text

OCR_BACKENDS = ("surya", "ocria-nano", "tesseract")


def parse_models(stdout: str) -> set[str]:
    """Model package names from `lit models list` output."""
    names: set[str] = set()
    for line in stdout.splitlines():
        m = re.match(r"\s*([A-Za-z0-9._-]+)@\d", line)
        if m:
            names.add(m.group(1))
    return names


def installed_models() -> set[str]:
    r = subprocess.run(["lit", "models", "list"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"lit models list failed: {r.stderr.strip()}")
    return parse_models(r.stdout)


def require_backend(backend: str, installed: set[str]) -> str | None:
    """Error text when `backend` cannot run, else None.

    lit's implicit default degrades from ocria-nano to tesseract with
    --ocr-language eng when the model cache is missing, without a warning:
    measured -0.24 folded token-F1 against the OCRia-nano path on a
    historical Hungarian corpus (-0.23 on a clean modern receipt). Refuse to
    run rather than degrade silently.
    """
    if backend == "surya":
        return None  # its own llama-server, not a lit model package
    if backend == "ocria-nano" and "ocria-nano" not in installed:
        return ("ocria-nano is not installed and lit would silently fall back to "
                "tesseract/eng (measured -0.24 folded token-F1). "
                "Run `lit models pull ocria-nano`, or pass --ocr-backend tesseract.")
    return None


def lit_cmd(inp: Path, outpath: Path, fmt: str, backend: str, lang: str) -> list[str]:
    """Explicit OCR command. lit's own default language is eng, which is
    near-useless for Hungarian; the tesseract path must ask for hun."""
    cmd = ["lit", "parse", str(inp), "--format", fmt,
           "--ocr-backend", backend, "-o", str(outpath)]
    if backend == "tesseract":
        cmd += ["--ocr-language", lang]
    return cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ocrpipe")
    ap.add_argument("input", help="PDF or image file")
    ap.add_argument("--out", required=True, help="output prefix (no extension)")
    ap.add_argument("--format", default="markdown", choices=["markdown", "text"])
    ap.add_argument("--ocr-backend", default="surya", choices=list(OCR_BACKENDS),
                    help="explicit OCR engine; surya (default) needs llama-server-surya, "
                         "the lit path can silently degrade to tesseract/eng")
    ap.add_argument("--ocr-language", default="hun",
                    help="tesseract language pack; ignored by ocria-nano (lit default: eng)")
    ap.add_argument("--surya-url", default=os.environ.get("OCRPIPE_SURYA_URL", surya.DEFAULT_URL),
                    help="OpenAI-compatible endpoint of llama-server-surya")
    ap.add_argument("--surya-dpi", type=int, default=surya.DEFAULT_DPI,
                    help=f"page render DPI for the surya backend "
                         f"(default {surya.DEFAULT_DPI})")
    ap.add_argument("--surya-mode", choices=["full", "blocks"], default="full",
                    help="full: one call per page; blocks: layout + one call per block")
    ap.add_argument("--surya-split", choices=["auto", "off"], default="off",
                    help="split two-page spreads at the gutter (default off; "
                         "auto helps spread batches, measured mixed elsewhere)")
    ap.add_argument("--surya-rotate", choices=["auto", "0", "90", "180", "270"],
                    default="auto",
                    help="page rotation; auto needs OSD agreement and errs to 0")
    args = ap.parse_args(argv)

    inp = Path(args.input)
    if not inp.exists():
        print(f"error: no such file: {inp}", file=sys.stderr)
        return 2

    if args.ocr_backend != "surya":
        err = require_backend(args.ocr_backend, installed_models())
        if err:
            print(f"error: {err}", file=sys.stderr)
            return 2

    t0 = time.time()
    if args.ocr_backend == "surya":
        try:
            raw = surya.parse(inp, url=args.surya_url, dpi=args.surya_dpi, log=print,
                              mode=args.surya_mode,
                              split=args.surya_split == "auto",
                              rotate=None if args.surya_rotate == "auto" else int(args.surya_rotate))
        except surya.SuryaError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    else:
        with tempfile.TemporaryDirectory() as td:
            outpath = Path(td) / "out.md"
            r = subprocess.run(
                lit_cmd(inp, outpath, args.format, args.ocr_backend, args.ocr_language),
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                print(f"error: lit parse failed:\n{r.stderr}", file=sys.stderr)
                return 1
            raw = outpath.read_text(encoding="utf-8")
    t_ocr = time.time() - t0

    d = HuDict()
    # guard per line: token-local rules are line-independent, and flags
    # carry their line index for the corrector's line selection
    guarded_lines: list[str] = []
    all_changes: list[dict] = []
    all_flags: list[dict] = []
    for li, line in enumerate(raw.splitlines()):
        res = guard_text(line, d)
        guarded_lines.append(res.text)
        for c in res.changes:
            cd = asdict(c)
            cd["line"] = li
            all_changes.append(cd)
        for f in res.flags:
            fd = asdict(f)
            fd["line"] = li
            all_flags.append(fd)
    res_text = "\n".join(guarded_lines)
    n_changes, n_flags = len(all_changes), len(all_flags)

    prefix = Path(args.out)
    Path(str(prefix) + ".md").write_text(res_text, encoding="utf-8")
    Path(str(prefix) + ".flags.json").write_text(
        json.dumps(
            {
                "input": str(inp),
                "tokens_raw": len(raw.split()),
                "changes": all_changes,
                "flags": all_flags,
                "engine": args.ocr_backend,
                "timing": {"ocr_s": round(t_ocr, 2), "total_s": round(time.time() - t0, 2)},
            },
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )

    rules: dict[str, int] = {}
    for c in all_changes:
        rules[c["rule"]] = rules.get(c["rule"], 0) + 1
    kinds: dict[str, int] = {}
    for f in all_flags:
        kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
    print(f"tokens={len(raw.split())} changes={n_changes} {rules} "
          f"flags={n_flags} {kinds} ocr={t_ocr:.1f}s total={time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
