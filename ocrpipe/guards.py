"""Deterministic token-local guards over OCR text. Contract v1.1.

Rules:
  - digit-lock: a token is locked (never modified) if it contains a digit
    run (digit followed/preceded by digit or numeric punct) or a digit at
    its edge — numbers, dates, measurements. An isolated digit between
    letters (OCR 1/l confusion, e.g. "me1lékelt") is NOT locked: it may be
    repaired only to a digit-free dictionary form, and is flagged.
  - rule l1: 1 <-> l substitution inside a token when the variant is in
    the dictionary and the original is not.
  - rule accent: single-accent addition, unique dictionary hit only.
  - flags: symbol tokens, locked mixed tokens, tokens still unknown after
    repair.

All repairs are substitution-only: token count and order never change.
Dictionary lookups are batched through hunspell (affix-aware).
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

from .dict_hu import HuDict

DIGIT_RUN = re.compile(r"\d")
# digit run OR digit at edge -> locked
LOCKED = re.compile(r"(^\d|\d$|\d[\d.,°/%]|[\d.,°/%]\d)")
# non-Latin-script or non-word chars => symbol-bearing token
SYMBOL_CHARS = re.compile(
    r"[^0-9A-Za-zÀ-ɏ.,;:!?%°/()\-–—'\"«»\[\]#&@+=×\s]", re.UNICODE
)

# per-vowel accent options: unaccented vowel -> its accented forms; ü/ö
# can only deepen to ű/ő (OCRia confusion), accented vowels stay untouched
_ACCENT_OPTS = {
    "a": "á", "e": "é", "i": "í", "o": "óöő", "u": "úüű",
    "ü": "ű", "ö": "ő",
    "A": "Á", "E": "É", "I": "Í", "O": "ÓÖŐ", "U": "ÚÜŰ",
    "Ü": "Ű", "Ö": "Ő",
}


def _accent_candidates(core: str, max_vowels: int = 6) -> list[str]:
    """All accent assignments at vowel positions.

    Substitution-only: vowel count and consonants unchanged. Cap the
    number of variable positions so the candidate set stays batchable
    (6 vowels -> at most 4^6 = 4096 candidates).

    All-caps tokens of <= 2 letters are abbreviations, not words: hunspell
    accepts accent variants of several of them ("AM" -> "ám" is valid), so
    the dictionary gate cannot filter those. Repairing them corrupts domain
    markers (measured on the menza receipt: "AM" -> "ÁM" 16x, accent-F1
    +3.1pp when skipped, full-corpus accent mean +0.0033).
    """
    import itertools

    if core.isupper() and sum(1 for ch in core if ch.isalpha()) <= 2:
        return []
    positions = [i for i, ch in enumerate(core) if ch in _ACCENT_OPTS]
    if not positions or len(positions) > max_vowels:
        return []
    options = [[core[i]] + list(_ACCENT_OPTS[core[i]]) for i in positions]
    out: list[str] = []
    for combo in itertools.product(*options):
        v = list(core)
        for i, ch in zip(positions, combo):
            v[i] = ch
        s = "".join(v)
        if s != core:
            out.append(s)
    return out


def _best_accent(core: str, is_bad, candidates: list[str] | None = None) -> str | None:
    """Unique minimum-cost accent assignment, or None.

    Ties at the lowest change count are rejected (flagged, not guessed) —
    e.g. "vasarnap" -> "vasárnap" (1 change) wins over "vásárnap" (2), but
    two equally cheap valid forms mean genuine ambiguity.
    """
    if candidates is None:
        candidates = _accent_candidates(core)
    hits = [v for v in candidates if not is_bad(v)]
    if not hits:
        return None
    costs = [sum(1 for a, b in zip(core, v) if a != b) for v in hits]
    mc = min(costs)
    best = [v for v, co in zip(hits, costs) if co == mc]
    return best[0] if len(best) == 1 else None


@dataclass
class Change:
    token_pos: int
    original: str
    repaired: str
    rule: str  # "l1" | "accent"


@dataclass
class Flag:
    token_pos: int
    token: str
    kind: str  # "symbol" | "alnum_mix" | "unknown_word"


@dataclass
class GuardResult:
    text: str
    changes: list[Change] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)


def _l1_variants(core: str) -> list[str]:
    # Only the digit-free direction: OCR writes "1" where the truth is "l".
    # The reverse (l -> 1) would introduce a digit, which the digit-lock
    # forbids and the apply loop rejects — generating it would be dead work.
    out = []
    if "1" in core:
        out.append(core.replace("1", "l"))
    if "I" in core:
        out.append(core.replace("I", "l"))
    return [v for v in dict.fromkeys(out) if v != core]


def guard_text(text: str, d: HuDict) -> GuardResult:
    tokens = text.split(" ")

    # pass 0: split punct, classify
    cores: list[str | None] = []       # None -> untouchable as-is
    prepost: list[tuple[str, str]] = []
    repairable: list[int] = []         # positions eligible for repair
    locked_mix: list[int] = []         # locked tokens containing digits
    symbol: list[int] = []             # symbol-bearing tokens

    for pos, tok in enumerate(tokens):
        if not tok:
            cores.append(None)
            prepost.append(("", ""))
            continue
        pre, post = _split_punct(tok)
        core = tok[len(pre): len(tok) - len(post)] if post else tok[len(pre):]
        if not core:
            cores.append(None)
            prepost.append((pre, post))
            if SYMBOL_CHARS.search(pre + post):
                symbol.append(pos)
            continue
        if DIGIT_RUN.search(core):
            if LOCKED.search(core) or any(ch.isspace() for ch in core):
                # whitespace inside a token would corrupt the hunspell
                # line-per-word batch; treat like a locked mix, never repair
                cores.append(None)
                locked_mix.append(pos)
            else:
                cores.append(core)
                repairable.append(pos)
            prepost.append((pre, post))
            continue
        letters = core.replace("-", "").replace("'", "")
        if SYMBOL_CHARS.search(core) or not letters or not all(
            ("A" <= c <= "z") or ("À" <= c <= "ɏ") for c in letters
        ):
            cores.append(None)
            symbol.append(pos)
            prepost.append((pre, post))
            continue
        cores.append(core)
        repairable.append(pos)
        prepost.append((pre, post))

    # pass 1: batch-dictionary all originals + variants of repairables
    originals = [cores[p] for p in repairable if cores[p]]
    variants: dict[int, list[str]] = {}
    for p in repairable:
        c = cores[p]
        if not c:
            continue
        vs = list(_l1_variants(c))
        # accent candidates are unreachable for digit tokens (apply gate
        # below) — generating them would be dead hunspell lookups
        if not DIGIT_RUN.search(c):
            vs += _accent_candidates(c)
        if vs:
            variants[p] = vs
    all_words = list(dict.fromkeys(originals + [v for vs in variants.values() for v in vs]))
    bad = d.misspelled(all_words)
    is_bad = lambda w: w.lower() in bad  # noqa: E731

    # pass 2: apply rules
    out = list(tokens)
    changes: list[Change] = []
    flags: list[Flag] = []
    for pos in locked_mix:
        flags.append(Flag(pos, tokens[pos], "alnum_mix"))
    for pos in symbol:
        flags.append(Flag(pos, tokens[pos], "symbol"))
    for pos in repairable:
        c = cores[pos]
        if not c:
            continue
        pre, post = prepost[pos]
        if not is_bad(c):
            continue  # correct as-is
        # rule l1
        newc = None
        has_digit = bool(DIGIT_RUN.search(c))
        for v in _l1_variants(c):
            if has_digit and DIGIT_RUN.search(v):
                continue  # never leave a digit in a repaired confusion token
            if not has_digit and DIGIT_RUN.search(v):
                continue  # never introduce a digit into a clean token
            if not is_bad(v):
                newc = v
                changes.append(Change(pos, tokens[pos], pre + v + post, "l1"))
                break
        # rule accent (only if l1 didn't fire and token has no digit)
        if newc is None and not has_digit:
            best = _best_accent(c, is_bad, variants.get(pos))
            if best is not None:
                newc = best
                changes.append(Change(pos, tokens[pos], pre + best + post, "accent"))
        if newc is not None:
            out[pos] = pre + newc + post
        else:
            flags.append(Flag(pos, tokens[pos], "alnum_mix" if DIGIT_RUN.search(c) else "unknown_word"))

    return GuardResult(" ".join(out), changes, flags)


def _split_punct(tok: str) -> tuple[str, str]:
    """Leading and trailing non-word punctuation of a token."""
    pre = ""
    post = ""
    i = 0
    while i < len(tok) and _is_punct_char(tok[i]):
        pre += tok[i]
        i += 1
    j = len(tok)
    while j > i and _is_punct_char(tok[j - 1]):
        j -= 1
        post = tok[j] + post
    return pre, post


def _is_punct_char(ch: str) -> bool:
    if ch.isalnum() or ch == "_":
        return False
    return not ("À" <= ch <= "ɏ")
