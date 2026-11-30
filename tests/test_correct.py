"""Tests for the corrector's acceptance guard and line selection.

Uses a stub model/tokenizer so the guard logic is testable without weights.
"""
from __future__ import annotations
import contextlib
import sys
import types

# The acceptance guard does not need the training stack. When torch is not
# installed, give `correct_lines` a minimal stand-in so these stub-model tests
# still exercise the guard instead of failing at the import.
try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    sys.modules.setdefault(
        "torch", types.SimpleNamespace(no_grad=lambda: contextlib.nullcontext())
    )

from ocrpipe.correct import (
    CorrectResult,
    _guard_violation,
    correct_lines,
    flagged_line_indices,
)


class StubTokenizer:
    def __init__(self, outputs):
        self._q = list(outputs)

    def __call__(self, batch, **kw):
        return {"input_ids": [[0] * 4 for _ in batch]}

    def batch_decode(self, gen, skip_special_tokens=True):
        n = len(gen)
        outs, self._q = self._q[:n], self._q[n:]
        return outs


class StubModel:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.eval_called = False

    def eval(self):
        self.eval_called = True

    def generate(self, **kw):
        n = len(kw["input_ids"])
        return [[0] * 4] * n


def make_stub(outputs):
    tok = StubTokenizer(outputs)
    return StubModel(tok), tok


class TestGuardViolation:
    def test_digit_mismatch_detected(self):
        assert _guard_violation("terhelés 73,8 kN", "terhelés 73.8 kN") == "digit-run mismatch"
        assert _guard_violation("73,8 kN", "7,38 kN") == "digit-run mismatch"

    def test_word_count_mismatch_detected(self):
        assert _guard_violation("a b c", "a b") == "word-count mismatch"
        assert _guard_violation("a b", "a b c") == "word-count mismatch"

    def test_clean_pass(self):
        assert _guard_violation("a terhelés 73,8 kN", "a teherbírás 73,8 kN") is None

    def test_digit_changes_always_rejected_at_corrector(self):
        # even an l-confusion fix is rejected here: the corrector never
        # touches digits, the guard layer owns internal-1 repairs
        assert _guard_violation("fö1dszintes ház", "földszintes ház") == "digit-run mismatch"


class TestFlaggedSelection:
    def test_only_correct_kinds_selected(self):
        flags = [
            {"line": 1, "kind": "unknown_word"},
            {"line": 2, "kind": "symbol"},
            {"line": 3, "kind": "alnum_mix"},
            {"line": 4, "kind": "unknown_word"},
        ]
        assert flagged_line_indices(flags) == {1, 2, 4}


class TestCorrectLines:
    LINES = [
        "a vizsgálat során",              # 0: clean
        "a terfogatsürüség változása",    # 1: flagged
        "terhelés 73,8 kN/m2 mélyen",     # 2: flagged (with digits)
        "",                                # 3: empty
        "a mRe1 kérdése",                 # 4: flagged
    ]

    def test_good_corrections_accepted(self):
        outputs = {
            1: "a térfogatsűrűség változása",
            2: "terhelés 73,8 kN/m2 mélyen",   # unchanged
            4: "a mRe1 kérdése",              # unchanged
        }
        stub_outputs = [outputs[i] for i in (1, 2, 4)]
        model, tok = make_stub(stub_outputs)
        res = correct_lines(self.LINES, {1, 2, 4}, model, tok)
        assert res.lines[1] == outputs[1]
        assert 1 in res.accepted and 2 in res.accepted
        assert not res.rejected

    def test_digit_breaking_output_rejected(self):
        # todo order is sorted(flagged) = [1, 2, 4]
        stub_outputs = ["a térfogatsűrűség változása", "terhelés 73.8 kN/m2 mélyen", "a mRe1 kérdése"]
        model, tok = make_stub(stub_outputs)
        res = correct_lines(self.LINES, {1, 2, 4}, model, tok)
        assert 2 in res.rejected
        assert res.lines[2] == self.LINES[2]          # fallback kept
        assert res.lines[1] == "a térfogatsűrűség változása"

    def test_word_count_change_rejected(self):
        stub_outputs = ["a térfogatsűrűség", "terhelés 73,8 kN/m2 mélyen", "a mRe1 kérdése"]
        model, tok = make_stub(stub_outputs)
        res = correct_lines(self.LINES, {1, 2, 4}, model, tok)
        assert 1 in res.rejected
        assert res.lines[1] == self.LINES[1]

    def test_empty_flag_set_noop(self):
        model, tok = make_stub([])
        res = correct_lines(self.LINES, set(), model, tok)
        assert res.lines == self.LINES
        assert not res.accepted and not res.rejected

    def test_failure_proof_digit_breaking_corrector_caught(self):
        # contract: a digit-breaking corrector variant must be caught by the
        # acceptance guard: simulated by a stub that rewrites digits
        stub_outputs = ["a térfogatsűrűség változása", "terhelés 738 kN/m2 mélyen", "a mRel kérdése"]
        model, tok = make_stub(stub_outputs)
        res = correct_lines(self.LINES, {1, 2, 4}, model, tok)
        assert 2 in res.rejected and 4 in res.rejected
        assert res.lines[2] == self.LINES[2]
        assert res.lines[4] == self.LINES[4]
        assert set(res.rejected.values()) == {"digit-run mismatch"}
