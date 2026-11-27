from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from handwriting.config import load_config
from handwriting.data.iam import load_manifest
from handwriting.eval.metrics import corpus_cer, corpus_wer
from handwriting.models.critic import FrozenTrOCR
from handwriting.runtime import pick_device


def evaluate_split(manifest: Path, split: str, model_name: str, device_name: str, batch_size: int = 8) -> dict:
    records = [record for record in load_manifest(manifest) if record.split == split and record.text.strip()]
    if not records:
        raise ValueError(f"No {split} lines in {manifest}")
    device = pick_device(device_name)
    reader = FrozenTrOCR(model_name, device)
    hypotheses: list[str] = []
    references: list[str] = []
    images: list[Image.Image] = []
    texts: list[str] = []

    def flush() -> None:
        if not images:
            return
        hypotheses.extend(reader.read(images))
        references.extend(texts)
        images.clear()
        texts.clear()
        print(f"read {len(hypotheses)}/{len(records)}", flush=True)

    for record in records:
        images.append(Image.open(record.image).convert("RGB"))
        texts.append(record.text)
        if len(images) >= batch_size:
            flush()
    flush()
    report = {
        "model": model_name,
        "split": split,
        "n": len(references),
        "cer": corpus_cer(hypotheses, references),
        "wer": corpus_wer(hypotheses, references),
        "cer_lower": corpus_cer(hypotheses, references, lower=True),
        "wer_lower": corpus_wer(hypotheses, references, lower=True),
        "device": str(device),
    }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure frozen TrOCR on real IAM lines.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    manifest = Path(cfg["manifest"])
    if args.limit:
        records = [record for record in load_manifest(manifest) if record.split == args.split][: args.limit]
        subset = manifest.with_suffix(f".{args.split}.{args.limit}.jsonl")
        from handwriting.data.iam import write_manifest

        write_manifest(records, subset)
        manifest = subset
        for record in records:
            record.split = args.split
    report = evaluate_split(manifest, args.split, cfg["critic_eval"], cfg["device"])
    destination = Path(cfg["floor_report"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
