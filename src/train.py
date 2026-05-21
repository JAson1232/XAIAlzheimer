from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from data_loader import build_dataloaders
from model import build_model

ROOT = Path(__file__).resolve().parent.parent


def evaluate(model, loader, device, criterion=None):
    model.eval()
    all_preds, all_targets, all_probs = [], [], []
    total_loss, n_batches = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            if criterion is not None:
                total_loss += criterion(logits, y).item()
                n_batches += 1
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    probs = np.concatenate(all_probs)
    metrics = {
        "accuracy": accuracy_score(targets, preds),
        "precision_macro": precision_score(targets, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(targets, preds, average="macro", zero_division=0),
        "f1_macro": f1_score(targets, preds, average="macro", zero_division=0),
    }
    if criterion is not None and n_batches:
        metrics["loss"] = total_loss / n_batches
    return metrics, preds, targets, probs


def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="train", leave=False)
    for x, y in pbar:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
        pbar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{total_correct/total:.4f}")
    return total_loss / total, total_correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50", "simple"])
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(ROOT / "models"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = ROOT / "outputs"
    metrics_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    loaders = build_dataloaders(
        args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    class_names = loaders["class_names"]
    num_classes = len(class_names)
    print(f"classes ({num_classes}): {class_names}")
    print(f"sizes — train: {loaders['n_train']}  val: {loaders['n_val']}  test: {loaders['n_test']}")

    model = build_model(num_classes=num_classes, backbone=args.backbone, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_val_acc = 0.0
    best_path = out_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], optimizer, criterion, device, scaler
        )
        val_metrics, *_ = evaluate(model, loaders["val"], device, criterion)
        scheduler.step()
        elapsed = time.time() - t0
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
            "time_s": elapsed,
        }
        history.append(record)
        print(
            f"[{epoch:02d}/{args.epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1_macro']:.4f} ({elapsed:.1f}s)"
        )
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": class_names,
                    "backbone": args.backbone,
                    "num_classes": num_classes,
                    "epoch": epoch,
                    "val_acc": best_val_acc,
                },
                best_path,
            )
            print(f"  -> saved best model (val_acc={best_val_acc:.4f})")

    # final test evaluation with best model
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics, preds, targets, _ = evaluate(model, loaders["test"], device)
    cm = confusion_matrix(targets, preds).tolist()
    report = classification_report(targets, preds, target_names=class_names, output_dict=True, zero_division=0)
    print("\n=== Test ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    summary = {
        "args": vars(args),
        "class_names": class_names,
        "history": history,
        "best_val_acc": best_val_acc,
        "test_metrics": test_metrics,
        "test_confusion_matrix": cm,
        "test_classification_report": report,
    }
    with open(metrics_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved summary to {metrics_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
