from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from handwriting.config import load_config
from handwriting.data.dataset import StyleDataset
from handwriting.data.iam import LineRecord, load_manifest
from handwriting.data.images import center_window, load_line_tensor
from handwriting.models.style_jepa import StyleEncoder, StylePredictor, WriterHead, jepa_losses
from handwriting.runtime import pick_device, set_seed


def writer_retrieval(
    encoder: StyleEncoder,
    records: list[LineRecord],
    device: torch.device,
    height: int,
    width: int,
    style_width: int,
) -> dict:
    grouped: dict[str, list[LineRecord]] = defaultdict(list)
    for record in records:
        if record.split == "test" and record.text.strip():
            grouped[record.writer_id].append(record)
    chosen: list[LineRecord] = []
    for lines in grouped.values():
        chosen.extend(lines[:8])
    if len(chosen) < 2:
        return {"n": len(chosen), "retrieval": None, "chance": None}
    embeddings = []
    writers: list[str] = []
    encoder.eval()
    with torch.no_grad():
        batch: list[torch.Tensor] = []
        batch_writers: list[str] = []
        for record in chosen:
            image = load_line_tensor(record.image, height, width)
            batch.append(center_window(image, style_width))
            batch_writers.append(record.writer_id)
            if len(batch) == 32:
                latent = encoder(torch.stack(batch).to(device))
                embeddings.append(F.normalize(latent, dim=-1).cpu())
                writers.extend(batch_writers)
                batch = []
                batch_writers = []
        if batch:
            latent = encoder(torch.stack(batch).to(device))
            embeddings.append(F.normalize(latent, dim=-1).cpu())
            writers.extend(batch_writers)
    matrix = torch.cat(embeddings, dim=0)
    similarity = matrix @ matrix.T
    similarity.fill_diagonal_(-1)
    neighbor = similarity.argmax(dim=1)
    hits = sum(writers[index] == writers[int(other)] for index, other in enumerate(neighbor))
    counts: dict[str, int] = defaultdict(int)
    for writer in writers:
        counts[writer] += 1
    pairs = len(writers) * (len(writers) - 1)
    chance = sum(count * (count - 1) for count in counts.values()) / pairs
    return {
        "n": len(writers),
        "writers": len(counts),
        "retrieval": hits / len(writers),
        "chance": chance,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the style encoder with a same-writer JEPA loss.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = pick_device(cfg["device"])
    records = load_manifest(Path(cfg["manifest"]))
    dataset = StyleDataset(
        records,
        "train",
        int(cfg["image_height"]),
        int(cfg["image_width"]),
        int(cfg["style_width"]),
        int(cfg["style_views"]),
    )
    if len(dataset) < 2:
        raise SystemExit("Style training needs at least two writers with two lines each")
    batch_size = min(int(cfg["style_batch_size"]), len(dataset))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=len(dataset) > batch_size)
    encoder = StyleEncoder(int(cfg["style_dim"])).to(device)
    predictor = StylePredictor(int(cfg["style_dim"])).to(device)
    writer_head = WriterHead(int(cfg["style_dim"]), len(dataset.writers)).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(predictor.parameters()) + list(writer_head.parameters()),
        lr=float(cfg["style_lr"]),
        weight_decay=0.0,
    )
    steps = int(args.steps or cfg["style_steps"])
    step = 0
    encoder.train()
    predictor.train()
    while step < steps:
        for crops, writer_index in loader:
            crops = crops.to(device)
            writer_index = writer_index.to(device)
            losses = jepa_losses(encoder, predictor, crops, writer_head, writer_index)
            loss = (
                losses["prediction"]
                + float(cfg["style_variance_weight"]) * losses["variance"]
                + float(cfg["style_covariance_weight"]) * losses["covariance"]
                + float(cfg["style_writer_weight"]) * losses["writer"]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 20 == 0 or step == 1:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "loss": float(loss.detach()),
                            "prediction": float(losses["prediction"].detach()),
                            "variance": float(losses["variance"].detach()),
                            "covariance": float(losses["covariance"].detach()),
                            "writer": float(losses["writer"].detach()),
                        }
                    ),
                    flush=True,
                )
            if step >= steps:
                break
    checkpoint = {
        "encoder": encoder.state_dict(),
        "predictor": predictor.state_dict(),
        "writer_head": writer_head.state_dict(),
        "writers": dataset.writers,
        "style_dim": int(cfg["style_dim"]),
        "steps": steps,
    }
    destination = Path(cfg["style_checkpoint"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)
    report = writer_retrieval(
        encoder,
        records,
        device,
        int(cfg["image_height"]),
        int(cfg["image_width"]),
        int(cfg["style_width"]),
    )
    report["checkpoint"] = str(destination)
    report["steps"] = steps
    report_path = Path(cfg["style_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
