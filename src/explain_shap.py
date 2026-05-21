from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

from data_loader import IMG_SIZE
from explain_utils import (
    ROOT,
    load_checkpoint,
    load_image_as_uint8,
    normalize_for_model,
    pick_test_samples,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "best_model.pt"))
    ap.add_argument("--data-root", default=str(ROOT / "data" / "combined_images"))
    ap.add_argument("--n-per-class", type=int, default=2)
    ap.add_argument("--n-bg", type=int, default=20, help="background images for the explainer")
    ap.add_argument("--n-evals", type=int, default=2000,
                    help="masker evaluations for the partition explainer")
    ap.add_argument("--explainer", default="gradient",
                    choices=["gradient", "deep", "partition"])
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "shap"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  explainer: {args.explainer}")

    model, class_names, _ = load_checkpoint(args.ckpt, device)
    rng = np.random.default_rng(args.seed)

    samples = pick_test_samples(args.data_root, class_names, n_per_class=args.n_per_class, seed=args.seed)
    print(f"will explain {len(samples)} samples")

    # Build a background set by sampling across all classes
    bg_samples = pick_test_samples(args.data_root, class_names,
                                   n_per_class=max(1, args.n_bg // len(class_names)),
                                   seed=args.seed + 1)
    bg_imgs = np.stack([load_image_as_uint8(b["path"]) for b in bg_samples])
    bg_tensor = normalize_for_model(bg_imgs).to(device)
    print(f"background tensor: {tuple(bg_tensor.shape)}")

    records = []

    if args.explainer in ("gradient", "deep"):
        if args.explainer == "gradient":
            explainer = shap.GradientExplainer(model, bg_tensor)
        else:
            explainer = shap.DeepExplainer(model, bg_tensor)

        for i, s in enumerate(samples):
            img = load_image_as_uint8(s["path"])
            x = normalize_for_model(img).to(device)

            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            pred_idx = int(np.argmax(probs))
            pred_conf = float(probs[pred_idx])
            true_idx = s["label_idx"]

            # SHAP values for ALL classes, we visualize the predicted class
            shap_values = explainer.shap_values(x, nsamples=200) if args.explainer == "gradient" \
                else explainer.shap_values(x)

            # GradientExplainer returns ndarray (1, C, H, W, num_classes) in recent shap
            if isinstance(shap_values, list):
                # legacy: list per class of (1, C, H, W)
                sv_per_class = [sv[0] for sv in shap_values]  # (C, H, W) each
            else:
                arr = shap_values
                if arr.ndim == 5 and arr.shape[-1] == len(class_names):
                    sv_per_class = [arr[0, ..., k] for k in range(len(class_names))]
                elif arr.ndim == 5 and arr.shape[1] == len(class_names):
                    sv_per_class = [arr[0, k] for k in range(len(class_names))]
                else:
                    raise ValueError(f"Unexpected shap_values shape: {arr.shape}")

            # collapse channels for visualization (sum abs over channels keeps spatial info)
            sv_pred = sv_per_class[pred_idx]              # (C, H, W) or (H, W, C)
            if sv_pred.ndim == 3 and sv_pred.shape[0] == 3:
                sv_pred_2d = sv_pred.sum(axis=0)
            elif sv_pred.ndim == 3 and sv_pred.shape[-1] == 3:
                sv_pred_2d = sv_pred.sum(axis=-1)
            else:
                sv_pred_2d = sv_pred

            # plot 4-panel: original, pred-class heatmap, all-class heatmaps, summary
            fig = plt.figure(figsize=(16, 8))
            gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])

            ax0 = fig.add_subplot(gs[0, 0])
            ax0.imshow(img); ax0.set_title(f"Original\ntrue: {s['label_name']}"); ax0.axis("off")

            ax1 = fig.add_subplot(gs[0, 1])
            vmax = float(np.abs(sv_pred_2d).max() or 1e-9)
            ax1.imshow(img, alpha=0.5)
            ax1.imshow(sv_pred_2d, cmap="seismic", vmin=-vmax, vmax=vmax, alpha=0.6)
            ax1.set_title(f"SHAP overlay — '{class_names[pred_idx]}'")
            ax1.axis("off")

            ax2 = fig.add_subplot(gs[0, 2])
            im2 = ax2.imshow(sv_pred_2d, cmap="seismic", vmin=-vmax, vmax=vmax)
            ax2.set_title("SHAP heatmap (pred class)")
            ax2.axis("off")
            plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

            # mask of strongest +SHAP regions
            ax3 = fig.add_subplot(gs[0, 3])
            pos_mask = (sv_pred_2d > np.quantile(sv_pred_2d, 0.95)).astype(float)
            ax3.imshow(img)
            ax3.imshow(pos_mask, cmap="Greens", alpha=0.45)
            ax3.set_title("Top 5% +SHAP regions")
            ax3.axis("off")

            # one heatmap per class on bottom row
            for k, cname in enumerate(class_names[:4]):
                axk = fig.add_subplot(gs[1, k])
                sv_k = sv_per_class[k]
                if sv_k.ndim == 3 and sv_k.shape[0] == 3:
                    sv_k_2d = sv_k.sum(axis=0)
                elif sv_k.ndim == 3 and sv_k.shape[-1] == 3:
                    sv_k_2d = sv_k.sum(axis=-1)
                else:
                    sv_k_2d = sv_k
                vmax_k = float(np.abs(sv_k_2d).max() or 1e-9)
                axk.imshow(img, alpha=0.4)
                axk.imshow(sv_k_2d, cmap="seismic", vmin=-vmax_k, vmax=vmax_k, alpha=0.6)
                axk.set_title(f"{cname}  p={probs[k]:.3f}")
                axk.axis("off")

            ok = "OK" if pred_idx == true_idx else "MISCLASSIFIED"
            fig.suptitle(
                f"SHAP — true: {s['label_name']} | pred: {class_names[pred_idx]} ({pred_conf:.3f}) | {ok}",
                fontsize=14,
            )
            plt.tight_layout()
            out_path = out_dir / f"shap_{i:02d}_{s['label_name']}__pred_{class_names[pred_idx]}.png"
            plt.savefig(out_path, dpi=120, bbox_inches="tight")
            plt.close(fig)

            records.append({
                "sample_index": i,
                "image_path": s["path"],
                "true_label": s["label_name"],
                "true_idx": true_idx,
                "predicted_label": class_names[pred_idx],
                "predicted_idx": pred_idx,
                "predicted_confidence": pred_conf,
                "all_class_probs": {cname: float(probs[k]) for k, cname in enumerate(class_names)},
                "shap_pred_class_pos_sum": float(sv_pred_2d[sv_pred_2d > 0].sum()),
                "shap_pred_class_neg_sum": float(sv_pred_2d[sv_pred_2d < 0].sum()),
                "shap_abs_max": float(vmax),
                "output_image": str(out_path),
            })
            print(f"  [{i+1}/{len(samples)}] {s['label_name']} -> {class_names[pred_idx]} ({pred_conf:.3f})  [{ok}]")
    else:
        raise NotImplementedError("Only gradient/deep explainers wired up here.")

    summary_path = out_dir / "shap_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"class_names": class_names, "explainer": args.explainer, "explanations": records}, f, indent=2)
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
