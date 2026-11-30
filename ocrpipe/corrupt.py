"""OCRia-measured corruption profile for synthetic training pairs.

The substitution table is derived from the aligned diff statistics of
OCRia output vs verified Hungarian transcripts (accent drops
dominate; 1/l confusion next; exotic substitutions rare). Applied only
to alpha tokens without digits: digit-containing tokens are never
touched.
"""
from __future__ import annotations
import random
import re

# (target, replacement, probability per occurrence)
SUBS: list[tuple[str, str, float]] = [
    ("é", "e", 0.35), ("é", "ë", 0.02), ("é", "ė", 0.02),
    ("á", "a", 0.30), ("á", "4", 0.03),
    ("ő", "o", 0.30), ("ő", "6", 0.06), ("ő", "ô", 0.02),
    ("ű", "u", 0.30), ("ű", "ü", 0.05),
    ("ö", "o", 0.25),
    ("ü", "u", 0.25),
    ("ó", "o", 0.30), ("ó", "6", 0.03),
    ("ú", "u", 0.25),
    ("í", "i", 0.20),
    ("É", "E", 0.20), ("Á", "A", 0.15), ("Ő", "O", 0.15),
    ("Ű", "U", 0.15), ("Ö", "O", 0.12), ("Ü", "U", 0.12),
    ("Ó", "O", 0.15), ("Ú", "U", 0.12), ("Í", "I", 0.10),
]
L_TO_1 = 0.03  # per lowercase 'l', measured on a two-page spread sample

_DIGIT = re.compile(r"\d")


def _corrupt_token(tok: str, rng: random.Random) -> str:
    if _DIGIT.search(tok):
        return tok  # digit-lock at data level
    out = []
    for ch in tok:
        replaced = False
        for target, rep, p in SUBS:
            if ch == target and rng.random() < p:
                out.append(rep)
                replaced = True
                break
        if not replaced:
            if ch == "l" and rng.random() < L_TO_1:
                out.append("1")
            else:
                out.append(ch)
    return "".join(out)


def profile_corrupt(line: str, rng: random.Random) -> str:
    """Corrupt one GT line without touching digits or word structure."""
    return " ".join(_corrupt_token(t, rng) for t in line.split(" "))


def corruption_rate(clean: str, corrupted: str) -> float:
    """Fraction of alpha tokens changed (diagnostic)."""
    a, b = clean.split(" "), corrupted.split(" ")
    changed = sum(1 for x, y in zip(a, b) if x != y)
    return changed / max(1, len(a))
