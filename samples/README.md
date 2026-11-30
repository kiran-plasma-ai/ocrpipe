# Sample documents

Four public-domain sources for trying the pipeline. The scans are **not**
bundled in this repository: they are large, and an OCR repository gains
nothing from shipping page images. `fetch.sh` downloads the source files and
extracts the same page ranges that the examples use:

```sh
./samples/fetch.sh
ls samples/local
```

| local file | source | pages | why it is useful |
|---|---|---|---|
| `hu_1872_philologiai_kozlony_pp17-19.pdf` | [Philologiai Közlöny 2 (1872)](https://archive.org/details/Philologiai_Kozlony_2_1872) | printed 17-19 | historical letterpress, old orthography, Latin and Greek terms |
| `hu_1906_vari_classica_philologia_pp13-15.pdf` | [Vári, A classica-philologia encyclopaediája (1906)](https://archive.org/details/Vari_A_classica-philologia_1906) | printed XIII-XV | clean print, long Hungarian prose paragraphs |
| `hu_1900_koszenbanya_cover.pdf` | [Kőszénbánya és Téglagyár Társulat brochure (c. 1900)](https://archive.org/details/koszenbanya-1900-a) | PDF 1-2 | decorative type, mixed Hungarian and German, handwriting |
| `hu_1907_ady_endre_form.jpg` | [Ady Endre membership form (1907)](https://commons.wikimedia.org/wiki/File:Ady_Endre_felv%C3%A9teli_k%C3%A9relme_a_szabadk%C5%91m%C5%B1vess%C3%A9gbe,_1._oldal.jpg) | page 1 | printed labels plus Hungarian handwriting |

Try the clean print sample first:

```sh
python -m ocrpipe.cli samples/local/hu_1906_vari_classica_philologia_pp13-15.pdf --out out/sample
```

The 1900 brochure and the Ady form are useful for testing the crop review and
for setting expectations: handwriting will need a human.

No transcript is bundled. A verified transcript has to be written or checked
against the image, and that is the point of the review stage. If you add one,
keep it next to the sample and describe how it was verified.

Generated reference outputs for all four samples are in
[`reference/`](reference/README.md). They are the unedited default-pipeline
output, useful as a baseline and a regression fixture, not as ground truth.

`fetch.sh` writes to `samples/local/`, which is ignored by git. Source and
license details are in [ATTRIBUTION.md](ATTRIBUTION.md).
