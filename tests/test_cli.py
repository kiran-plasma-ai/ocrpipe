"""CLI contract: OCR engine is chosen explicitly, never by lit's implicit
default, and the tesseract fallback asks for Hungarian.

Lit degrades silently: with no pulled model it OCRs with tesseract and its
own default --ocr-language eng, measured -0.24 folded token-F1 against the
OCRia-nano path on a historical Hungarian corpus. These tests pin the guard
rails that make that degradation impossible to hit by accident.
"""
from __future__ import annotations
from pathlib import Path

from ocrpipe.cli import lit_cmd, parse_models, require_backend

LIT_MODELS = """\
ocria-nano@1.0.0  59.9 MB  /home/u/.cache/liteparse/models/ocria-nano
"""


class TestModelList:
    def test_parses_package_name(self):
        assert parse_models(LIT_MODELS) == {"ocria-nano"}

    def test_empty_output_means_nothing_installed(self):
        assert parse_models("") == set()


class TestBackendRequirement:
    def test_missing_ocria_is_refused_with_actionable_error(self):
        err = require_backend("ocria-nano", set())
        assert err is not None
        assert "lit models pull ocria-nano" in err
        assert "tesseract/eng" in err

    def test_installed_ocria_passes(self):
        assert require_backend("ocria-nano", {"ocria-nano"}) is None

    def test_tesseract_needs_no_model_package(self):
        assert require_backend("tesseract", set()) is None


class TestLitCommand:
    def test_backend_is_always_explicit(self):
        cmd = lit_cmd(Path("in.pdf"), Path("o.md"), "markdown", "ocria-nano", "hun")
        assert cmd[cmd.index("--ocr-backend") + 1] == "ocria-nano"
        assert "--ocr-language" not in cmd

    def test_tesseract_requests_hungarian_not_lit_default_eng(self):
        cmd = lit_cmd(Path("in.pdf"), Path("o.md"), "text", "tesseract", "hun")
        assert cmd[cmd.index("--ocr-backend") + 1] == "tesseract"
        assert cmd[cmd.index("--ocr-language") + 1] == "hun"

    def test_input_and_output_round_trip(self):
        cmd = lit_cmd(Path("/a/b.pdf"), Path("/t/out.md"), "markdown", "ocria-nano", "hun")
        assert cmd[:4] == ["lit", "parse", "/a/b.pdf", "--format"]
        assert cmd[cmd.index("-o") + 1] == "/t/out.md"
