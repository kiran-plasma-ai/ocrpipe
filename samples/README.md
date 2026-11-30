# Sample documents

Four public-domain excerpts for trying the pipeline and for bug reports. They
are intentionally different:

| file | content | why it is here |
|---|---|---|
| `hu_1872_philologiai_kozlony_pp17-19.pdf` | 1872 scholarly journal, letterpress | clean historical print, old orthography, Latin and Greek terms |
| `hu_1906_vari_classica_philologia_pp13-15.pdf` | 1906 scholarly book, letterpress | clean historical print, long Hungarian prose paragraphs |
| `hu_1900_koszenbanya_cover.pdf` | c. 1900 company brochure, cover and handwritten note | decorative type, mixed Hungarian and German, handwriting |
| `hu_1907_ady_endre_form.jpg` | 1907 membership form filled by Ady Endre | printed labels plus Hungarian handwriting |

The scans are excerpts. No transcript is bundled: a verified transcript has to
be written or checked against the image, and that is the point of the review
stage. If you add one, keep it next to the sample and describe how it was
verified.

Try the clean print sample first:

```sh
python -m ocrpipe.cli samples/hu_1906_vari_classica_philologia_pp13-15.pdf --out out/sample
```

The 1900 brochure and the Ady form are useful for testing the crop review and
for setting expectations: handwriting will need a human.

Source and license details are in [ATTRIBUTION.md](ATTRIBUTION.md).
