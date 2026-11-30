"""Training pipeline: GT transcript lines -> corrupted pairs -> hut5-base.

    python -m ocrpipe.train_corrector --docs A.md B.md ... --out MODEL_DIR
"""
from __future__ import annotations
import argparse
import random
import re
import sys
from pathlib import Path

from .corrupt import profile_corrupt

MAX_CHARS = 220
MIN_WORDS = 3

_SKIP_MARKERS = ("[?]", "[sic]", "[…]", "|", "![]", "---", "#")


def clean_gt_lines(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        ln = re.sub(r"^\s*>\s?", "", raw).strip()
        if not ln or any(m in ln for m in _SKIP_MARKERS):
            continue
        if ln.startswith(("##", "*(")):
            continue
        words = ln.split(" ")
        if not (MIN_WORDS <= len(words) <= 60) or len(ln) > MAX_CHARS:
            continue
        lines.append(ln)
    return lines


def build_pairs(docs: list[Path], variants: int = 4, seed: int = 42) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    for doc in docs:
        for line in clean_gt_lines(doc):
            for _ in range(variants):
                corrupted = profile_corrupt(line, rng)
                if corrupted != line:
                    pairs.append((corrupted, line))
    rng.shuffle(pairs)
    return pairs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="train_corrector")
    ap.add_argument("--docs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0, help="cap pairs (dev)")
    args = ap.parse_args(argv)

    pairs = build_pairs(args.docs, args.variants, args.seed)
    if args.limit:
        pairs = pairs[: args.limit]
    if len(pairs) < 50:
        print(f"error: only {len(pairs)} pairs — check docs", file=sys.stderr)
        return 2
    split = max(1, int(len(pairs) * 0.05))
    dev, train = pairs[:split], pairs[split:]
    print(f"pairs: {len(train)} train / {len(dev)} dev", flush=True)

    import torch
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    model_id = "GaborMadarasz/hut5-base"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

    def encode(pairs):
        src = [p[0] for p in pairs]
        tgt = [p[1] for p in pairs]
        enc = tok(src, truncation=True, max_length=256, padding=False)
        dec = tok(tgt, truncation=True, max_length=256, padding=False)
        enc["labels"] = dec["input_ids"]
        return {k: list(v) for k, v in enc.items()}  # plain dict: transformers 5
        # wraps BatchEncoding specially in the collator

    from datasets import Dataset

    train_ds = Dataset.from_dict(encode(train))
    dev_ds = Dataset.from_dict(encode(dev))

    targs = Seq2SeqTrainingArguments(
        output_dir=str(args.out) + "-ckpt",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr,
        warmup_steps=50,
        max_steps=args.max_steps,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=0,
        use_cpu=True,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
    )
    trainer.train()

    # sanity BEFORE saving: sentinel emission means the fine-tune never
    # overcame the span-corruption prior — fail fast, don't poison the
    # model dir (the oracle gate skips on model presence)
    import torch
    model.eval()
    sample = dev[:10]
    enc = tok([p[0] for p in sample], return_tensors="pt", truncation=True,
              max_length=256, padding=True)
    with torch.no_grad():
        gen = model.generate(**enc, max_length=256, num_beams=4)
    preds = tok.batch_decode(gen, skip_special_tokens=True)
    bad = sum(1 for p in preds if "<extra_id_" in p or not p.strip())
    for (src, gold), p in zip(sample, preds):
        print(f"SANITY src={src[:60]!r}\n       gold={gold[:60]!r}\n       pred={p[:60]!r}", flush=True)
    if bad:
        print(f"error: {bad}/10 sanity predictions emit sentinels — training failed, not saved", flush=True)
        return 3

    model.save_pretrained(str(args.out))
    tok.save_pretrained(str(args.out))
    print(f"saved to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
