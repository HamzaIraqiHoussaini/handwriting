from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from handwriting.config import load_config
from handwriting.data.dataset import LineDataset, collate_lines
from handwriting.data.iam import load_manifest
from handwriting.data.images import batch_center_window
from handwriting.models.critic import FrozenTrOCR
from handwriting.models.generator import LineGenerator, generator_step
from handwriting.models.style_jepa import StyleEncoder
from handwriting.runtime import pick_device, set_seed


def load_style_encoder(path: Path, device: torch.device) -> tuple[StyleEncoder, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    encoder = StyleEncoder(int(checkpoint["style_dim"]))
    encoder.load_state_dict(checkpoint["encoder"])
    encoder.to(device)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder, checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the line generator against frozen TrOCR.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = pick_device(cfg["device"])
    records = load_manifest(Path(cfg["manifest"]))
    alphabet = Path(cfg["data_root"], "alphabet.txt").read_text(encoding="utf-8")
    dataset = LineDataset(
        records,
        "train",
        int(cfg["image_height"]),
        int(cfg["image_width"]),
        int(cfg["style_width"]),
        int(cfg["ref_count"]),
        alphabet,
        int(cfg["max_chars"]),
    )
    if len(dataset) < 1:
        raise SystemExit("Generator training needs lines from writers with at least two lines")
    batch_size = min(int(cfg["gen_batch_size"]), len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(dataset) > batch_size,
        collate_fn=collate_lines,
    )
    encoder, _style_ckpt = load_style_encoder(Path(cfg["style_checkpoint"]), device)
    model = LineGenerator(
        vocab=len(alphabet) + 1,
        style_dim=int(cfg["style_dim"]),
        max_chars=int(cfg["max_chars"]),
        diffusion_steps=int(cfg["diffusion_steps"]),
    ).to(device)
    existing = Path(cfg["generator_checkpoint"])
    trained_steps = 0
    if existing.exists():
        previous = torch.load(existing, map_location=device, weights_only=False)
        # Keep the trained autoencoder. The denoiser is reinitialized because it
        # now predicts the clean latent rather than the noise.
        same_task = (
            int(previous.get("diffusion_steps", -1)) == int(cfg["diffusion_steps"])
            and previous.get("prediction") == "x0"
        )
        if same_task:
            model.load_state_dict(previous["model"])
            trained_steps = int(previous.get("steps", 0))
        else:
            vae_weights = {key: value for key, value in previous["model"].items() if key.startswith("vae.")}
            model.load_state_dict(vae_weights, strict=False)
    critic = FrozenTrOCR(cfg["critic_train"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["gen_lr"]))
    steps = int(args.steps or cfg["gen_steps"])
    step = 0
    last_parts: dict[str, float] = {}
    model.train()
    while step < steps:
        for images, references, tokens, texts, _writers in loader:
            images = images.to(device)
            references = references.to(device)
            tokens = tokens.to(device)
            batch, views, channels, height, width = references.shape
            with torch.no_grad():
                style = encoder(references.reshape(batch * views, channels, height, width))
                style = style.view(batch, views, -1).mean(dim=1)
            total, decoded, parts = generator_step(
                model,
                images,
                tokens,
                style,
                kl_weight=float(cfg["kl_weight"]),
            )
            timestep = parts["timestep"]
            low = timestep <= 0.15 * model.schedule.steps
            high = timestep >= 0.85 * model.schedule.steps
            if (low or high) and step % int(cfg["content_every"]) == 0:
                content = critic.loss(decoded, texts)
                predicted_style = encoder(batch_center_window(decoded, int(cfg["style_width"])))
                style_loss = F.mse_loss(
                    F.normalize(predicted_style, dim=-1),
                    F.normalize(style, dim=-1),
                )
                total = total + float(cfg["content_loss_weight"]) * content + float(cfg["style_loss_weight"]) * style_loss
                parts["content"] = float(content.detach())
                parts["style"] = float(style_loss.detach())
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            last_parts = {"step": step, "loss": float(total.detach()), **parts}
            if step % 5 == 0 or step == 1:
                print(json.dumps(last_parts), flush=True)
            if step >= steps:
                break
    destination = Path(cfg["generator_checkpoint"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "alphabet": alphabet,
            "style_dim": int(cfg["style_dim"]),
            "max_chars": int(cfg["max_chars"]),
            "diffusion_steps": int(cfg["diffusion_steps"]),
            "prediction": "x0",
            "image_height": int(cfg["image_height"]),
            "image_width": int(cfg["image_width"]),
            "steps": trained_steps + steps,
        },
        destination,
    )
    report = {"checkpoint": str(destination), "steps": trained_steps + steps, "last": last_parts}
    report_path = Path(cfg["generator_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
