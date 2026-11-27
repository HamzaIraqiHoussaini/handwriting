from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from handwriting.config import load_config
from handwriting.data.images import center_window, pil_to_tensor, render_stroke
from handwriting.data.strokes import StrokeSample, discover_strokes, load_stroke_manifest, write_stroke_manifest
from handwriting.models.stroke_decoder import StrokeDecoder, stroke_loss, teacher_force
from handwriting.models.style_jepa import StyleEncoder
from handwriting.runtime import pick_device, set_seed
from handwriting.textutil import build_alphabet, encode_text


def ensure_samples(cfg: dict) -> tuple[list[StrokeSample], dict]:
    manifest = Path(cfg["stroke_manifest"])
    if manifest.exists():
        return load_stroke_manifest(manifest)
    root = Path(cfg["stroke_root"])
    samples = discover_strokes(root)
    if not samples:
        raise SystemExit(f"No IAM-OnDB strokes found under {root}")
    summary = write_stroke_manifest(samples, manifest)
    print(json.dumps(summary))
    return samples, summary["norm"]


def crop_sample(
    sample: StrokeSample,
    norm: dict,
    max_len: int,
    height: int,
    width: int,
    style_width: int,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """One training crop. The style image is this crop, not the whole page."""
    count = len(sample.dx)
    start = random.randint(0, count - max_len) if count > max_len else 0
    end = min(count, start + max_len)
    raw_dx = np.asarray(sample.dx[start:end], dtype=np.float32)
    raw_dy = np.asarray(sample.dy[start:end], dtype=np.float32)
    pen = np.asarray(sample.pen[start:end], dtype=np.float32)
    image = render_stroke(raw_dx.tolist(), raw_dy.tolist(), pen.astype(np.int32).tolist(), height, width)
    crop = center_window(pil_to_tensor(image, height, width), style_width)
    dx = np.clip(raw_dx / norm["dx_std"], -3.0, 3.0)
    dy = np.clip(raw_dy / norm["dy_std"], -3.0, 3.0)
    sequence = torch.from_numpy(np.stack([dx, dy, pen], axis=-1))
    return sequence, crop, sample.text


def collate(batch, alphabet: str, max_chars: int, device: torch.device):
    length = max(item[0].shape[0] for item in batch)
    sequences = []
    padding = []
    tokens = []
    for sequence, text in batch:
        pad = length - sequence.shape[0]
        if pad:
            sequence = torch.cat([sequence, torch.zeros(pad, 3)], dim=0)
        sequences.append(sequence)
        padding.append([False] * (length - pad) + [True] * pad)
        tokens.append(encode_text(text, alphabet, max_chars))
    return (
        torch.stack(sequences).to(device),
        torch.tensor(padding, dtype=torch.bool, device=device),
        torch.tensor(tokens, dtype=torch.long, device=device),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the autoregressive stroke decoder on IAM-OnDB.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = pick_device(cfg["device"])
    samples, norm = ensure_samples(cfg)
    usable = [sample for sample in samples if len(sample.dx) >= 2]
    if not usable:
        raise SystemExit("No stroke sequences with at least two points")
    alphabet = build_alphabet([sample.text for sample in usable]) or " "
    style_ckpt = torch.load(cfg["style_checkpoint"], map_location=device, weights_only=False)
    encoder = StyleEncoder(int(style_ckpt["style_dim"])).to(device)
    encoder.load_state_dict(style_ckpt["encoder"])
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    model = StrokeDecoder(
        vocab=len(alphabet) + 1,
        style_dim=int(cfg["style_dim"]),
        hidden=int(cfg["stroke_hidden"]),
        max_len=int(cfg["stroke_max_len"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    steps = int(args.steps or cfg["stroke_steps"])
    batch_size = 8
    last = {}
    model.train()
    for step in range(1, steps + 1):
        picks = [random.randrange(len(usable)) for _ in range(min(batch_size, len(usable)))]
        batch = []
        crops = []
        for index in picks:
            sequence, crop, text = crop_sample(
                usable[index],
                norm,
                int(cfg["stroke_max_len"]),
                int(cfg["image_height"]),
                int(cfg["image_width"]),
                int(cfg["style_width"]),
            )
            batch.append((sequence, text))
            crops.append(crop)
        sequences, padding, tokens = collate(batch, alphabet, min(32, int(cfg["max_chars"])), device)
        with torch.no_grad():
            style = encoder(torch.stack(crops).to(device))
        inputs, targets = teacher_force(sequences)
        predicted = model(inputs, style, tokens, padding)
        loss = stroke_loss(predicted, targets, padding)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last = {"step": step, "loss": float(loss.detach())}
        if step % 20 == 0 or step == 1:
            print(json.dumps(last), flush=True)
    destination = Path(cfg["stroke_checkpoint"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "alphabet": alphabet,
            "style_dim": int(cfg["style_dim"]),
            "hidden": int(cfg["stroke_hidden"]),
            "max_len": int(cfg["stroke_max_len"]),
            "norm": norm,
            "steps": steps,
        },
        destination,
    )
    report = {
        "checkpoint": str(destination),
        "samples": len(usable),
        "writers": len({sample.writer_id for sample in usable}),
        "steps": steps,
        "last": last,
    }
    Path(cfg["stroke_report"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["stroke_report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
