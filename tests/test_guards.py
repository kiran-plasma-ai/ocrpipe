"""Unit tests for the guard layer.

Failure proof: test_digit_property_detects_mutation injects a simulated
digit-editing rule and shows the property harness fires.
"""
from __future__ import annotations
import re

from ocrpipe.dict_hu import HuDict
from ocrpipe.guards import guard_text

D = HuDict()


def digits_of(text: str) -> list[str]:
    return re.findall(r"\d[\d.,°/%]*", text)


class TestDigitLock:
    def test_locked_tokens_unchanged(self):
        src = "A terhelés 73,8 kN/m2 és 2,03 m mélyen, 1940. junius 21."
        res = guard_text(src, D)
        # numbers/dates byte-identical (accent repair may legitimately fire
        # on alpha words like junius -> június)
        assert digits_of(res.text) == digits_of(src)
        for tok in ("73,8", "2,03", "1940."):
            assert tok in res.text
        # junius -> június must actually fire (non-vacuous rule check)
        assert len(res.changes) >= 1
        assert {ch.rule for ch in res.changes} == {"accent"}
        assert "június" in res.text

    def test_edge_digit_locked(self):
        # mRe1: digit at token edge -> locked, flagged, never repaired
        src = "a mRe1 vizsgálat során"
        res = guard_text(src, D)
        assert "mRe1" in res.text
        assert any(f.kind == "alnum_mix" and f.token == "mRe1" for f in res.flags)

    def test_internal_confusion_repaired(self):
        # me1lékelt: isolated internal 1 = OCR l-confusion -> repaired, flagged
        src = "a me1lékelt okmány"
        res = guard_text(src, D)
        assert "mellékelt" in res.text
        assert any(c.rule == "l1" for c in res.changes)

    def test_digit_property_detects_mutation(self):
        src = "terhelés 73,8 kN"
        res = guard_text(src, D)
        assert digits_of(res.text) == digits_of(src)
        buggy = re.sub(r"(?<=\d),(?=\d)", ".", res.text)  # simulated broken rule
        assert digits_of(buggy) == ["73.8"]
        try:
            assert digits_of(buggy) == digits_of(src)
            raise SystemExit("property harness failed to detect digit mutation")
        except AssertionError:
            pass


class TestL1Repair:
    def test_one_to_l(self):
        res = guard_text("fo1yamatos vizsgálat", D)
        assert "folyamatos" in res.text
        assert any(c.rule == "l1" for c in res.changes)

    def test_valid_word_untouched(self):
        res = guard_text("a folyamatos munka", D)
        assert res.changes == []
        assert "folyamatos" in res.text


class TestAccentRepair:
    def test_single_accent(self):
        res = guard_text("vasarnap reggel", D)
        assert "vasárnap" in res.text
        assert any(c.rule == "accent" for c in res.changes)

    def test_multi_accent(self):
        # two accents, unique minimum-cost dictionary hit
        res = guard_text("kozepiskolai tanulmanyok", D)
        assert "középiskolai" in res.text
        assert any(c.rule == "accent" for c in res.changes)

    def test_multi_accent_deepens_umlaut(self):
        # ü -> ű upgrade is part of the candidate space
        res = guard_text("a suruseg merteke", D)
        assert "sűrűség" in res.text

    def test_min_cost_beats_partially_accented_valid_form(self):
        # "vasárnap" (1 change) wins over "vásárnap" (2 changes, also valid)
        from ocrpipe.guards import _best_accent
        valid = {"vasárnap", "vásárnap"}
        assert _best_accent("vasarnap", lambda w: w not in valid) == "vasárnap"

    def test_genuine_tie_rejected(self):
        # two equally cheap valid forms -> no guess
        from ocrpipe.guards import _best_accent
        valid = {"vasárnap", "vásarnap"}
        assert _best_accent("vasarnap", lambda w: w not in valid) is None

    def test_correctly_accented_untouched(self):
        res = guard_text("vasárnap reggel", D)
        assert res.changes == []


class TestAccentAbbreviations:
    """Short all-caps tokens are markers/abbreviations, not misspelled words.

    hunspell validates accent variants of some of them ("ám" is a word), so
    the dictionary gate alone re-accented receipt markers: "AM" (allergén-
    mentes) became "ÁM" 16x on one receipt. Measured guard fix: corpus
    accent-F1 0.6366 -> 0.6399, no folded change.
    """

    def test_receipt_marker_not_accent_repaired(self):
        res = guard_text("Tarhonya leves AM KÍMÉLŐ(H)", D)
        assert "AM" in res.text
        assert not any(c.original.strip("()") == "AM" for c in res.changes)

    def test_no_candidates_for_short_allcaps(self):
        from ocrpipe.guards import _accent_candidates
        assert _accent_candidates("AM") == []
        assert _accent_candidates("K") == []

    def test_three_letter_allcaps_still_has_candidates(self):
        from ocrpipe.guards import _accent_candidates
        assert _accent_candidates("VIZSGALAT") != []


class TestStructure:
    def test_token_count_preserved(self):
        src = ("A vizsgálat során fo1yamatos terhelés 73,8 kN "
               "és φ20 mm próbatest szerepel.")
        res = guard_text(src, D)
        assert len(res.text.split(" ")) == len(src.split(" "))

    def test_symbols_flagged(self):
        res = guard_text("a φ átmérőjű és ≈ értékű", D)
        syms = [f.token for f in res.flags if f.kind == "symbol"]
        assert any("φ" in t for t in syms)
        assert any("≈" in t for t in syms)

    def test_flags_carry_positions(self):
        src = "egy mRe1 két mRe3 három"
        res = guard_text(src, D)
        positions = [f.token_pos for f in res.flags if f.kind == "alnum_mix"]
        assert positions == [1, 3]


class TestDictionary:
    def test_hunspell_backend(self):
        assert "folyamatos" in D
        assert "alma" in D
        assert "zzzqxx" not in D
        # affix-aware: inflected forms verify
        assert "mellékelt" in D
