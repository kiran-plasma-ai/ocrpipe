# Reference outputs

These files are the unedited output of the default pipeline on the four sample
documents. They are a baseline and a regression reference, **not verified
transcripts**.

Generation details:

- Engine: Surya OCR 2.5, Q8_0 GGUF plus mmproj, served by
  `scripts/serve-surya.sh` through llama.cpp.
- Page extraction: the CLI defaults, 384 DPI render and ink trim, no spread
  split.
- Guards: the deterministic Hungarian layer was applied; the files contain the
  guarded text, not the raw OCR.
- No vision review pass was run, so no answer was merged and no digit was
  changed by a reviewer.

| file | pages | tokens | guard changes | flags | OCR time |
|---|---:|---:|---:|---:|---:|
| `hu_1872_philologiai_kozlony_pp17-19.md` | 3 | 741 | 33 | 99 | 19 s |
| `hu_1906_vari_classica_philologia_pp13-15.md` | 3 | 607 | 3 | 49 | 13 s |
| `hu_1900_koszenbanya_cover.md` | 2 | 216 | 21 | 153 | 13 s |
| `hu_1907_ady_endre_form.md` | 1 | 69 | 4 | 36 | 2 s |

The printed samples are close to what the engine can do on clean type. The 1900
brochure is decorative and bilingual, and the Ady form is handwriting: their
outputs are included to show where the review stage starts, not as a quality
target.

## Reproduce

```sh
./samples/fetch.sh          # downloads the sources into samples/local/
./scripts/serve-surya.sh    # in another terminal
./samples/regenerate.sh     # rewrites this directory
```

`regenerate.sh` also writes `*.flags.json` next to each output. Those files are
generated evidence and are ignored by git; run `python -m ocrpipe.regions` on
them to produce the crop review set.

Do not score these outputs against themselves. If you want to measure an
engine, write a verified transcript first and compare against that.
