"""Merge vision-reader answers back into guarded text.

    python -m ocrpipe.vision_merge PREFIX.md --answers A.json --out PREFIX.vision.md

Answers: [{"line": n, "original": str, "corrected": str}, ...]
Acceptance: "original" must occur in the claimed line, and the corrected
line must pass the shared digit guard. Rejections are logged, lines kept.
"""
from __future__ import annotations
import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .correct import _guard_violation


@dataclass
class MergeResult:
    lines: list[str]
    accepted: dict[int, str] = field(default_factory=dict)
    rejected: dict[int, str] = field(default_factory=dict)


def apply_vision(lines: list[str], answers: list[dict]) -> MergeResult:
    out = list(lines)
    accepted: dict[int, str] = {}
    rejected: dict[int, str] = {}
    for a in answers:
        li, orig, corr = a.get("line"), a.get("original", ""), a.get("corrected", "")
        if not isinstance(li, int) or not (0 <= li < len(lines)):
            rejected[li if isinstance(li, int) else -1] = "bad line index"
            continue
        # operate on the running line: earlier accepted answers on the same
        # line must survive later ones (review finding: silent reverts)
        current = out[li]
        if orig not in current:
            rejected[li] = "original not present in line"
            continue
        if corr == orig:
            continue  # reader confirms: no change
        new_line = current.replace(orig, corr, 1)
        if new_line == current:
            continue
        viol = _guard_violation(current, new_line)
        if viol is not None:
            rejected[li] = viol
            continue
        out[li] = new_line
        accepted[li] = new_line
    return MergeResult(out, accepted, rejected)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vision_merge")
    ap.add_argument("guarded", type=Path)
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    lines = args.guarded.read_text(encoding="utf-8").splitlines()
    answers = json.loads(args.answers.read_text(encoding="utf-8"))
    res = apply_vision(lines, answers)
    args.out.write_text("\n".join(res.lines) + "\n", encoding="utf-8")
    Path(str(args.out) + ".log.json").write_text(json.dumps(
        {"accepted": len(res.accepted), "rejected": len(res.rejected),
         "reject_reasons": sorted(set(res.rejected.values()))},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"accepted={len(res.accepted)} rejected={len(res.rejected)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
