from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def find_class_dirs(root: Path) -> Path:

    root = Path(root)
    candidates = []
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for p in [root, *root.rglob("*")]:
        if not p.is_dir():
            continue
        children = [c for c in p.iterdir() if c.is_dir()]
        if len(children) < 2:
            continue
        if all(
            any(f.suffix.lower() in img_exts for f in c.iterdir() if f.is_file())
            for c in children
        ):
            candidates.append(p)
    if not candidates:
        raise FileNotFoundError(f"No class folders found under {root}")
    # pick the candidate that maximizes total image files
    def count_imgs(p: Path) -> int:
        return sum(1 for f in p.rglob("*") if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    return max(candidates, key=count_imgs)


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_dataloaders(
    data_root: str | Path,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
):

    data_root = Path(data_root)

    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"

    if train_dir.is_dir() and (val_dir.is_dir() or test_dir.is_dir()):
        train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(train=True))
        # If only one of val/test exists, use it for both purposes
        if val_dir.is_dir():
            val_ds = datasets.ImageFolder(val_dir, transform=get_transforms(train=False))
        else:
            val_ds = datasets.ImageFolder(test_dir, transform=get_transforms(train=False))
        if test_dir.is_dir():
            test_ds = datasets.ImageFolder(test_dir, transform=get_transforms(train=False))
        else:
            test_ds = val_ds
        class_names = train_ds.classes
    else:
        # flat layout — find the class folder root
        class_root = find_class_dirs(data_root)
        full_train = datasets.ImageFolder(class_root, transform=get_transforms(train=True))
        full_eval = datasets.ImageFolder(class_root, transform=get_transforms(train=False))
        n = len(full_train)
        n_test = int(n * test_split)
        n_val = int(n * val_split)
        n_train = n - n_val - n_test
        gen = torch.Generator().manual_seed(seed)
        idx_train, idx_val, idx_test = random_split(range(n), [n_train, n_val, n_test], generator=gen)
        train_ds = torch.utils.data.Subset(full_train, list(idx_train))
        val_ds = torch.utils.data.Subset(full_eval, list(idx_val))
        test_ds = torch.utils.data.Subset(full_eval, list(idx_test))
        class_names = full_train.classes

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "class_names": class_names,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
    }


def denormalize(t: torch.Tensor) -> torch.Tensor:
    """Inverse of ImageNet normalization. Accepts a (C,H,W) or (N,C,H,W) tensor."""
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    if t.dim() == 3:
        t = t.unsqueeze(0)
        out = t * std + mean
        return out.squeeze(0).clamp(0, 1)
    return (t * std + mean).clamp(0, 1)
