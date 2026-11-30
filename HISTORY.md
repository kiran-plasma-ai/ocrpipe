# The path to the current workflow

This is a short engineering history: the models and approaches we tried, what
they measured, and why the shipped pipeline looks the way it does. It is
deliberately about decisions, not about one private archive.

The target never changed: turn scans of historical Hungarian documents into a
transcript a person can trust, on a local machine, without letting a model
silently rewrite a number.

## 1. Start with the best available OCR, then stop trusting it

The first pipeline was the simplest one: run an OCR model, apply small
deterministic repairs, emit Markdown. The OCR engine was OCRia-nano through
the `lit` CLI. It was fast and it was clearly better than Tesseract on this
material: about 0.15 mean folded token-F1 ahead across the evaluation set,
with Tesseract collapsing on multi-page tables. The Tesseract English fallback
was worse than useless for Hungarian, and `lit` could enter it silently, so
engine pinning became a hard rule early.

The important discovery was not the engine. It was the shape of the errors.
Most damage was mechanical: dropped accents, `l`/`1` confusion, digits that
looked like letters. A deterministic layer over the OCR text could repair a
useful fraction of that without a model, and it could record every decision.

That became the guard layer:

- digit lock: a token containing a digit is byte-identical on the way out;
- `l`/`1` repair only where the dictionary supports it;
- accent restoration, later extended to multi-accent words, using a
  Hungarian hunspell dictionary as the gate;
- a flag list for everything still suspicious, with line indices.

Measured effect was small but real and safe: accent-sensitive F1 improved by
about two points, folded F1 barely moved, and no digit was ever touched. The
lesson: before adding a model, exhaust the deterministic, auditable
transformations.

## 2. The learned-corrector detour

The obvious next step was a small sequence-to-sequence corrector. We
fine-tuned huT5-base on synthetic OCR-error to clean-line pairs, built from the
verified transcripts and a corruption profile measured from real OCR diffs.

Two iterations:

1. 605 pairs, default learning rate. The model emitted T5 sentinel tokens and
   hallucinated. The acceptance guard rejected every flagged line. Root cause:
   the span-corruption pretraining prior was untouched by so little data.
2. Roughly 4.8k pairs, lower learning rate, warmup, and a pre-save sentinel
   check so a broken model could never be saved. Output looked sane, but on
   the held-out document it regressed folded F1 by about 0.7 points and accent
   F1 by about 0.2. Of the accepted corrections, the dictionary judged some
   better, some worse, and most unchanged, with occasional confident
   hallucinations.

The corrector was parked. The model is not wired into the pipeline and the
revival condition is explicit: real aligned OCR pairs at volume, not synthetic
variants of a few hundred lines. The fallback was already pre-committed:
extend the deterministic accent rule instead. That gained a few tenths of a
point and never made a word up.

Lesson: at small data volume, a learned rewriter is a coin flip with good
manners. A dictionary-gated deterministic rule is boring and wins.

## 3. The review layer

OCR quality plateaus before the transcript is trustworthy. The remaining
problems are not uniform: a stamp, a handwritten note, a faint carbon copy, a
table cell. Some of them produce no text at all, so no text-repair stage can
help.

The response was to stop treating the model as the last stage. The pipeline
now emits evidence:

- one crop per flag, with the token highlighted by its bounding box;
- low-confidence character clusters;
- page margin bands, where stamps and marginalia live.

A human or a vision reader inspects the crops and writes answers. A strict
merge applies an answer only if the original text is present in the claimed
line and the corrected line still satisfies the digit-run and word-count
guards. A wrong answer is rejected, not averaged in.

This is slower than full automation and it is the point: the review stage is
where correctness is recovered, and it should be hard for it to make things
worse.

## 4. The engine search

With the guard and review contracts fixed, engine choice became an
optimization problem with a fixed downstream contract. Approaches tried:

| approach | role | result | decision |
|---|---|---|---|
| Tesseract (hun) | OCR | good on one clean page, collapses on long table scans | rejected as primary |
| OCRia-nano | OCR | best of the `lit` engines, ~0.15 mean F1 over Tesseract | shipped as the fast fallback |
| Image preprocessing (background division, CLAHE, upscale, Otsu) | carbon-copy rescue | best variant +0.9 pp, below the +3 pp bar; some variants hurt faint ink | rejected |
| Engine arbitration / per-line merge | combine OCR engines | no gain, and dictionary-validity selection confidently picked the wrong engine | rejected |
| Surya 2.5 | VLM OCR | ~+18 pp mean F1 over OCRia; 4-7 s/page | shipped as default |
| Hy-MT-3 30B | text post-correction | +5.4 pp folded, +7.8 pp accent on held-out, but removed 82 digit characters and is stochastic | rejected as an unattended stage |
| MiniCPM-OCR / Jev | output quality grader | reproduced English reference scores, but Hungarian page scores near zero with no ranking between good and bad pages | rejected |
| Inkling 2 Mini | general VLM OCR / reader | ties Surya on mean F1, 6-8x slower; +8.9 pp on the faint carbon copy; needs a prefill workaround for thinking loops; raw vision-reader merge was net negative | optional second engine only |

Two findings from this phase mattered more than the leaderboard:

- Page extraction is part of the model. On spread scans, ink-trimming and
  rendering at 384 DPI gained as much as a model upgrade. A stronger model fed
  the wrong pixels is just a more expensive mistake.
- Generative stages need structural limits. Hy-MT-3 was the best text repairer
  measured, and it is still unusable in front of a byte-preserving contract
  because it normalizes numbers. The digit lock is what makes a stochastic
  stage admissible at all.

The Inkling experiment added a second kind of limit. A general vision model
can read a clean page at Surya quality, but its default reasoning mode can
spend thousands of tokens thinking and sometimes loop to the cap with no
output. Forcing the content channel and adding a repeat penalty fixed most
pages; the remaining failures still need a page-level retry. It is a useful
optional engine for faint scans, not a default replacement.

## 5. Where the workflow landed

The shipped pipeline is:

1. local VLM OCR (Surya 2.5 by default) with measured page extraction;
2. deterministic Hungarian guards with a digit lock and a flag report;
3. crops for flags, low-confidence clusters, and margins;
4. human or vision review, merged back under the same digit guard.

The stage is frozen at this shape. Everything downstream of OCR is
engine-agnostic, so the OCR engine can change without breaking the contract.

## 6. What generalized

1. **Measure against verified transcripts, and measure more than one thing.**
   Folded F1 hides accent damage; accent F1 hides numeric damage. Numeric-run
   recall and digit deltas caught failures that F1 alone did not.
2. **Put a hard invariant around anything generative.** Digit lock, word
   count, ordered digit runs, and a recorded fallback. A rejected correction
   is cheaper than a plausible wrong number.
3. **Prefer deterministic repair before learned repair.** Dictionary-gated
   rules are auditable, cheap, and do not hallucinate.
4. **A learned corrector needs real error pairs.** Synthetic corruption of a
   small clean corpus teaches the model the corruption, not the document.
5. **The model is not the product.** Page rendering, crop evidence, and the
   merge contract decided more outcomes than the choice of checkpoint.
6. **Automate review last, and only with a precision gate.** An automated
   reader that is wrong two points more often than doing nothing is a
   regression, even if it clears the queue faster.
7. **Keep the negative results.** The rejected engines and rejected rules are
   the reason the current choices are defensible.

## 7. What is still open

- Review triage: a confidence model that orders crops without editing text.
- A bounding-box source that sees the same text as the flags; today a flag
  produced by one engine can miss the crop map built from another.
- Per-page engine routing: use the expensive engine only on the page classes
  where it measured a win.
- Scan quality. The carbon-copy class improved more from a better image than
  from any algorithm tried, and no preprocessing variant closed the gap.
