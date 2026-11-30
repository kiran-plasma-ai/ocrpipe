"""Surya backend contract: model-window scaling, HTML text extraction, and the
actionable error when the local server is down."""
from __future__ import annotations

import pytest
from PIL import Image

from ocrpipe import surya


class TestScaleToFit:
    def test_output_is_on_the_28px_grid_and_within_budget(self):
        img = Image.new("RGB", (5000, 4000))
        out = surya.scale_to_fit(img)
        assert out.size[0] % 28 == 0 and out.size[1] % 28 == 0
        assert out.size[0] * out.size[1] <= 3072 * 2048

    def test_small_image_is_upscaled_to_the_minimum(self):
        out = surya.scale_to_fit(Image.new("RGB", (100, 40)))
        assert out.size[0] * out.size[1] >= 1792 * 28


class TestHtmlToText:
    def test_image_descriptions_are_dropped_but_image_text_is_kept(self):
        html = ('<p>első sor</p>'
                '<img alt="stamp"/>'
                '<p class="img-desc">A black-and-white emblem of a shield.</p>'
                '<p class="img-text">IA20159002390645</p>')
        text = surya.html_to_text(html)
        assert "első sor" in text
        assert "IA20159002390645" in text
        assert "shield" not in text
        assert "stamp" not in text

    def test_table_cells_are_separated_and_rows_broken(self):
        text = surya.html_to_text("<table><tr><td>1,0</td><td>2,0</td></tr><tr><td>3,0</td><td>4,0</td></tr></table>")
        assert "1,0 2,0" in text
        assert "3,0 4,0" in text
        assert text.count("\n") >= 1

    def test_entities_are_decoded(self):
        assert surya.html_to_text("<p>Kiss&nbsp;János &amp; fia</p>") == "Kiss János & fia"


class TestServerGuard:
    def test_unreachable_server_raises_actionable_error(self):
        with pytest.raises(surya.SuryaError) as ei:
            surya.check_server("http://127.0.0.1:1/v1", timeout=0.5)
        assert "systemctl --user start llama-server-surya" in str(ei.value)

    def test_health_url_derived_from_openai_base(self):
        assert surya.health_url("http://127.0.0.1:8892/v1") == "http://127.0.0.1:8892/health"


class TestPagePreprocessing:
    def test_trim_removes_white_frame_around_ink(self):
        img = Image.new("RGB", (1000, 1400), "white")
        img.paste(Image.new("RGB", (600, 400), "black"), (200, 300))
        out = surya.trim_ink(img, pad_frac=0)
        assert out.size == (600, 400)

    def test_trim_keeps_blank_page_untouched(self):
        img = Image.new("RGB", (500, 700), "white")
        assert surya.trim_ink(img).size == (500, 700)

    def test_spread_is_split_at_the_gutter(self):
        img = Image.new("RGB", (1600, 700), "white")
        img.paste(Image.new("RGB", (600, 600), "black"), (80, 50))
        img.paste(Image.new("RGB", (600, 600), "black"), (920, 50))
        halves = surya.split_spread(img)
        assert len(halves) == 2
        assert halves[0].size[0] + halves[1].size[0] == 1600

    def test_portrait_page_is_not_split(self):
        img = Image.new("RGB", (900, 1400), "white")
        img.paste(Image.new("RGB", (700, 1200), "black"), (100, 100))
        assert len(surya.split_spread(img)) == 1

    def test_landscape_table_without_gutter_is_not_split(self):
        img = Image.new("RGB", (1600, 700), "white")
        img.paste(Image.new("RGB", (1500, 600), "black"), (50, 50))
        assert len(surya.split_spread(img)) == 1


class TestRotation:
    def _text_page(self):
        page = Image.new("RGB", (900, 1400), "white")
        for y in range(80, 1300, 60):
            page.paste(Image.new("RGB", (760, 14), "black"), (70, y))
        return page

    def test_osd_sideways_with_profile_evidence_rotates(self, monkeypatch):
        page = self._text_page().rotate(90, expand=True)  # real sideways page
        monkeypatch.setattr(surya, "_osd_rotation", lambda img: (90, 3.0))
        assert surya.detect_rotation(page) == 90

    def test_sideways_claims_without_osd_agreement_are_ignored(self, monkeypatch):
        page = self._text_page().rotate(90, expand=True)
        monkeypatch.setattr(surya, "_osd_rotation", lambda img: (0, 0.0))
        assert surya.detect_rotation(page) == 0

    def test_low_confidence_180_is_ignored(self, monkeypatch):
        monkeypatch.setattr(surya, "_osd_rotation", lambda img: (180, 1.5))
        assert surya.detect_rotation(self._text_page()) == 0

    def test_high_confidence_180_on_text_page_rotates(self, monkeypatch):
        monkeypatch.setattr(surya, "_osd_rotation", lambda img: (180, 6.0))
        assert surya.detect_rotation(self._text_page()) == 180

    def test_high_confidence_180_on_blank_page_is_ignored(self, monkeypatch):
        monkeypatch.setattr(surya, "_osd_rotation", lambda img: (180, 6.0))
        assert surya.detect_rotation(Image.new("RGB", (800, 1200), "white")) == 0

    def test_upright_text_page_is_untouched(self, monkeypatch):
        monkeypatch.setattr(surya, "_osd_rotation", lambda img: (0, 7.0))
        assert surya.detect_rotation(self._text_page()) == 0

    def test_apply_rotation_turns_clockwise(self):
        page = self._text_page().rotate(90, expand=True)
        fixed = surya.apply_rotation(page, 90)
        assert fixed.size == (900, 1400)
        assert surya._row_profile_variance(fixed) > surya._row_profile_variance(page)


class TestLayoutParsing:
    def test_json_with_fences_is_parsed(self):
        text = '```json\n[{"label":"Text","bbox":"10 20 300 400","count":50}]\n```'
        blocks = surya.parse_layout(text)
        assert blocks == [{"label": "Text", "bbox": [10.0, 20.0, 300.0, 400.0]}]

    def test_malformed_entries_are_dropped(self):
        text = '[{"label":"Text","bbox":"1 2 3"},{"label":"Table","bbox":"0 0 100 100"}]'
        assert surya.parse_layout(text) == [{"label": "Table", "bbox": [0.0, 0.0, 100.0, 100.0]}]

    def test_no_json_raises(self):
        with pytest.raises(surya.SuryaError):
            surya.parse_layout("I could not read this page.")

    def test_reading_order_rows_then_columns(self):
        blocks = [
            {"label": "Text", "bbox": [600, 100, 900, 200]},
            {"label": "Text", "bbox": [50, 105, 400, 195]},
            {"label": "Text", "bbox": [50, 500, 900, 600]},
        ]
        order = [(b["bbox"][0], b["bbox"][1]) for b in surya.sort_blocks(blocks)]
        assert order == [(50.0, 105.0), (600.0, 100.0), (50.0, 500.0)]

    def test_crop_bbox_scales_from_normalized(self):
        img = Image.new("RGB", (1000, 2000), "white")
        assert surya.crop_bbox(img, [100, 100, 200, 200], pad=0).size == (100, 200)
