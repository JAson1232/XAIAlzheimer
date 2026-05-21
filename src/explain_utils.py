from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from data_loader import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from model import build_model

ROOT = Path(__file__).resolve().parent.parent


def load_checkpoint(ckpt_path: str | Path, device: torch.device):
    """Load a trained model + class names from a saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    model = build_model(num_classes=ckpt["num_classes"], backbone=ckpt["backbone"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, class_names, ckpt


def normalize_for_model(x_uint8: np.ndarray) -> torch.Tensor:
    if x_uint8.ndim == 3:
        x_uint8 = x_uint8[None]
    t = torch.from_numpy(x_uint8).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (t - mean) / std


def make_predict_fn(model: torch.nn.Module, device: torch.device, batch_size: int = 64):

    @torch.no_grad()
    def predict(images_uint8: np.ndarray) -> np.ndarray:
        if images_uint8.dtype != np.uint8:
            images_uint8 = images_uint8.astype(np.uint8)
        outs = []
        for i in range(0, len(images_uint8), batch_size):
            batch = images_uint8[i : i + batch_size]
            x = normalize_for_model(batch).to(device)
            logits = model(x)
            outs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    return predict


def load_image_as_uint8(path: str | Path, size: int = IMG_SIZE) -> np.ndarray:
    """Load an image, resize, return HxWx3 uint8."""
    im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.array(im, dtype=np.uint8)


def pick_test_samples(
    data_root: str | Path,
    class_names: list[str],
    n_per_class: int = 1,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)
    data_root = Path(data_root)
    samples = []
    for ci, cname in enumerate(class_names):
        cdir = data_root / cname
        files = sorted(p for p in cdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            continue
        chosen = rng.choice(files, size=min(n_per_class, len(files)), replace=False)
        for p in chosen:
            samples.append({"path": str(p), "label_idx": ci, "label_name": cname})
    return samples


def denormalize_for_display(t: torch.Tensor) -> np.ndarray:
    if t.dim() == 4:
        t = t[0]
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (t.cpu() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
