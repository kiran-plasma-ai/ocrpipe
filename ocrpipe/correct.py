"""Inference: correct flagged lines with the fine-tuned corrector.

    python -m ocrpipe.correct MODEL --in PREFIX.md --flags PREFIX.flags.json \
        --out PREFIX.corrected.md

Acceptance guard: a corrected line is used only if its
ordered digit-run sequence and its word count equal the input's; otherwise
the input line is kept and the rejection logged.
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

DIGIT_RUNS = re.compile(r"\d[\d.,°/%]*")
CORRECT_KINDS = ("unknown_word", "symbol")


@dataclass
class CorrectResult:
    lines: list[str]
    accepted: dict[int, str] = field(default_factory=dict)   # line_idx -> corrected
    rejected: dict[int, str] = field(default_factory=dict)   # line_idx -> guard violation


def _guard_violation(src: str, out: str) -> str | None:
    if DIGIT_RUNS.findall(src) != DIGIT_RUNS.findall(out):
        return "digit-run mismatch"
    if len(src.split(" ")) != len(out.split(" ")):
        return "word-count mismatch"
    return None


def flagged_line_indices(flags: list[dict]) -> set[int]:
    return {f["line"] for f in flags if f.get("kind") in CORRECT_KINDS}


def correct_lines(
    lines: list[str],
    flagged: set[int],
    model,
    tokenizer,
    max_len: int = 256,
    num_beams: int = 4,
) -> CorrectResult:
    import torch

    accepted: dict[int, str] = {}
    rejected: dict[int, str] = {}
    out_lines = list(lines)
    todo = [i for i in sorted(flagged) if 0 <= i < len(lines) and lines[i].strip()]
    if not todo:
        return CorrectResult(out_lines, accepted, rejected)

    # chunked batches: one giant padded batch wastes most FLOPs on padding
    CHUNK = 16
    decoded: list[str] = []
    for s in range(0, len(todo), CHUNK):
        chunk_idx = todo[s: s + CHUNK]
        enc = tokenizer([lines[i] for i in chunk_idx], return_tensors="pt",
                        truncation=True, max_length=max_len, padding=True)
        with torch.no_grad():
            gen = model.generate(**enc, max_length=max_len, num_beams=num_beams)
        decoded.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))

    for i, corr in zip(todo, decoded):
        corr = corr.strip()
        viol = _guard_violation(lines[i], corr) if corr else "empty output"
        if viol is None:
            out_lines[i] = corr
            accepted[i] = corr
        else:
            rejected[i] = viol
    return CorrectResult(out_lines, accepted, rejected)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="correct")
    ap.add_argument("model", type=Path)
    ap.add_argument("--in", dest="inp", required=True, type=Path)
    ap.add_argument("--flags", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--all-lines", action="store_true",
                    help="ignore flags, correct every non-empty line")
    args = ap.parse_args(argv)

    if not args.model.exists():
        print(f"error: model not found: {args.model}", file=sys.stderr)
        return 2
    lines = args.inp.read_text(encoding="utf-8").splitlines()
    flags = json.loads(args.flags.read_text(encoding="utf-8")).get("flags", [])
    flagged = set(range(len(lines))) if args.all_lines else flagged_line_indices(flags)

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(args.model))
    model.eval()

    res = correct_lines(lines, flagged, model, tok)
    args.out.write_text("\n".join(res.lines) + "\n", encoding="utf-8")
    log = {
        "model": str(args.model),
        "flagged": len(flagged),
        "accepted": len(res.accepted),
        "rejected": len(res.rejected),
        "reject_reasons": sorted(set(res.rejected.values())),
    }
    Path(str(args.out) + ".log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"flagged={len(flagged)} accepted={len(res.accepted)} rejected={len(res.rejected)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
