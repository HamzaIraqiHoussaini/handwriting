from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from handwriting.config import load_config
from handwriting.data.iam import LineRecord, load_manifest
from handwriting.data.images import center_window, load_line_tensor, save_line_tensor
from handwriting.generate import generate_line, load_generator
from handwriting.models.critic import FrozenTrOCR
from handwriting.models.style_jepa import StyleEncoder, StylePredictor
from handwriting.runtime import pick_device, set_seed


def choose_writer(records: list[LineRecord], ref_count: int) -> tuple[str, list[LineRecord], LineRecord]:
    grouped: dict[str, list[LineRecord]] = defaultdict(list)
    for record in records:
        if record.split == "test" and record.text.strip():
            grouped[record.writer_id].append(record)
    for writer in sorted(grouped):
        lines = sorted(grouped[writer], key=lambda record: record.id)
        if len(lines) >= 2:
            references = lines[: max(1, min(ref_count, len(lines) - 1))]
            return writer, references, lines[len(references)]
    raise SystemExit("No held-out writer has two lines to enroll from")


def adapt_token(
    encoder: StyleEncoder,
    predictor: StylePredictor,
    crops: torch.Tensor,
    steps: int,
    lr: float,
    anchor: float,
) -> tuple[torch.Tensor, list[float]]:
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)
    last = predictor.net[-1]
    for parameter in last.parameters():
        parameter.requires_grad_(True)
    with torch.no_grad():
        latent = encoder(crops)
        initial = latent.mean(dim=0)
    token = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([token, *last.parameters()], lr=lr)
    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        predicted = predictor(token.view(1, -1)).squeeze(0)
        loss = ((predicted - latent) ** 2).mean() + anchor * F.mse_loss(token, initial)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return token.detach(), history


@torch.no_grad()
def rank_writer(
    encoder: StyleEncoder,
    image: torch.Tensor,
    records: list[LineRecord],
    true_writer: str,
    references: list[LineRecord],
    device: torch.device,
    height: int,
    width: int,
    style_width: int,
) -> dict:
    others = sorted({record.writer_id for record in records if record.split == "test" and record.writer_id != true_writer})
    candidates = [true_writer, *others[:9]]
    prototypes = {}
    for writer in candidates:
        lines = references if writer == true_writer else [record for record in records if record.writer_id == writer][:8]
        crops = [
            center_window(load_line_tensor(record.image, height, width), style_width)
            for record in lines
        ]
        if not crops:
            continue
        latent = encoder(torch.stack(crops).to(device))
        prototypes[writer] = F.normalize(latent.mean(dim=0), dim=0)
    crop = center_window(image.cpu(), style_width).unsqueeze(0).to(device)
    embedding = F.normalize(encoder(crop).squeeze(0), dim=0)
    scored = []
    for writer, prototype in prototypes.items():
        scored.append((writer, float(torch.dot(embedding, prototype))))
    scored.sort(key=lambda item: item[1], reverse=True)
    rank = 1 + [writer for writer, _score in scored].index(true_writer)
    return {"rank": rank, "candidates": len(scored), "scores": scored[:5]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Adapt a style token to a held-out writer and score the line.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = pick_device(cfg["device"])
    records = load_manifest(Path(cfg["manifest"]))
    writer, references, target = choose_writer(records, int(cfg["ref_count"]))
    style_ckpt = torch.load(cfg["style_checkpoint"], map_location=device, weights_only=False)
    encoder = StyleEncoder(int(style_ckpt["style_dim"])).to(device)
    predictor = StylePredictor(int(style_ckpt["style_dim"])).to(device)
    encoder.load_state_dict(style_ckpt["encoder"])
    predictor.load_state_dict(style_ckpt["predictor"])
    crops = torch.stack(
        [
            center_window(
                load_line_tensor(record.image, int(cfg["image_height"]), int(cfg["image_width"])),
                int(cfg["style_width"]),
            )
            for record in references
        ]
    ).to(device)
    token, history = adapt_token(
        encoder,
        predictor,
        crops,
        steps=int(cfg["adapt_steps"]),
        lr=float(cfg["adapt_lr"]),
        anchor=float(cfg["adapt_anchor"]),
    )
    out_dir = Path(cfg["enroll_dir"]) / writer
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(token.cpu(), out_dir / "style_token.pt")
    model, gen_ckpt = load_generator(Path(cfg["generator_checkpoint"]), device)
    image = generate_line(model, gen_ckpt, target.text, token.unsqueeze(0), int(cfg["sample_steps"]), device)
    image_path = out_dir / "sample.png"
    save_line_tensor(image, image_path)
    reader = FrozenTrOCR(cfg["critic_eval"], device)
    hypothesis = reader.read([Image.open(image_path).convert("RGB")])[0]
    from handwriting.eval.metrics import corpus_cer, corpus_wer

    ranking = rank_writer(
        encoder,
        image,
        records,
        writer,
        references,
        device,
        int(cfg["image_height"]),
        int(cfg["image_width"]),
        int(cfg["style_width"]),
    )
    report = {
        "writer_id": writer,
        "target_id": target.id,
        "target_text": target.text,
        "hypothesis": hypothesis,
        "cer": corpus_cer([hypothesis], [target.text]),
        "wer": corpus_wer([hypothesis], [target.text]),
        "references": [record.id for record in references],
        "adapt_loss_start": history[0],
        "adapt_loss_end": history[-1],
        "writer_rank": ranking,
        "image": str(image_path),
    }
    report_path = Path(cfg["enroll_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
