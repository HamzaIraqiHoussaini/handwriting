from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from handwriting.config import load_config
from handwriting.data.images import save_line_tensor
from handwriting.models.generator import LineGenerator
from handwriting.runtime import pick_device
from handwriting.textutil import encode_text, unknown_chars


def load_generator(path: Path, device: torch.device) -> tuple[LineGenerator, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = LineGenerator(
        vocab=len(checkpoint["alphabet"]) + 1,
        style_dim=int(checkpoint["style_dim"]),
        max_chars=int(checkpoint["max_chars"]),
        diffusion_steps=int(checkpoint["diffusion_steps"]),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint


def generate_line(
    model: LineGenerator,
    checkpoint: dict,
    text: str,
    style: torch.Tensor,
    steps: int,
    device: torch.device,
) -> torch.Tensor:
    missing = unknown_chars(text, checkpoint["alphabet"])
    if missing:
        raise SystemExit(f"Characters outside the IAM alphabet: {''.join(missing)}")
    token_ids = torch.tensor(
        [encode_text(text, checkpoint["alphabet"], int(checkpoint["max_chars"]))],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        image = model.sample(
            style.to(device),
            token_ids,
            steps,
            height=int(checkpoint["image_height"]),
            width=int(checkpoint["image_width"]),
        )
    return image[0].cpu()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw a line in an enrolled hand.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--text", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    device = pick_device(cfg["device"])
    model, checkpoint = load_generator(Path(cfg["generator_checkpoint"]), device)
    style = torch.load(args.token, map_location=device, weights_only=False)
    if style.ndim == 1:
        style = style.unsqueeze(0)
    image = generate_line(model, checkpoint, args.text, style, int(cfg["sample_steps"]), device)
    save_line_tensor(image, args.out)
    print(json.dumps({"out": args.out, "text": args.text}))


if __name__ == "__main__":
    main()
