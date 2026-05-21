from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import mark_boundaries
import shap

from explain_utils import (
    ROOT,
    load_checkpoint,
    load_image_as_uint8,
    make_predict_fn,
    normalize_for_model,
    pick_test_samples,
)


def to_2d(sv: np.ndarray) -> np.ndarray:
    if sv.ndim == 3 and sv.shape[0] == 3:
        return sv.sum(axis=0)
    if sv.ndim == 3 and sv.shape[-1] == 3:
        return sv.sum(axis=-1)
    return sv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "best_model.pt"))
    ap.add_argument("--data-root", default=str(ROOT / "data" / "combined_images"))
    ap.add_argument("--n-per-class", type=int, default=2)
    ap.add_argument("--num-lime-samples", type=int, default=1000)
    ap.add_argument("--n-bg", type=int, default=20)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "comparison"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, class_names, _ = load_checkpoint(args.ckpt, device)
    predict_fn = make_predict_fn(model, device, batch_size=64)

    samples = pick_test_samples(args.data_root, class_names, n_per_class=args.n_per_class, seed=args.seed)
    print(f"comparing on {len(samples)} samples")

    # background tensor for SHAP
    bg_samples = pick_test_samples(args.data_root, class_names,
                                   n_per_class=max(1, args.n_bg // len(class_names)),
                                   seed=args.seed + 1)
    bg_imgs = np.stack([load_image_as_uint8(b["path"]) for b in bg_samples])
    bg_tensor = normalize_for_model(bg_imgs).to(device)
    shap_expl = shap.GradientExplainer(model, bg_tensor)
    lime_expl = LimeImageExplainer()

    rows = []

    for i, s in enumerate(samples):
        img = load_image_as_uint8(s["path"])
        x = normalize_for_model(img).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        pred_idx = int(np.argmax(probs))
        true_idx = s["label_idx"]

        # LIME
        lime_out = lime_expl.explain_instance(
            img, predict_fn, top_labels=4, hide_color=0,
            num_samples=args.num_lime_samples, random_seed=args.seed,
        )
        local_exp = dict(lime_out.local_exp[pred_idx])
        seg = lime_out.segments
        lime_heat = np.vectorize(lambda sid: local_exp.get(sid, 0.0))(seg)
        _, lime_mask = lime_out.get_image_and_mask(
            label=pred_idx, positive_only=True, num_features=10, hide_rest=False,
        )

        # SHAP
        sv = shap_expl.shap_values(x, nsamples=200)
        if isinstance(sv, list):
            sv_pred = sv[pred_idx][0]
        else:
            arr = sv
            if arr.ndim == 5 and arr.shape[-1] == len(class_names):
                sv_pred = arr[0, ..., pred_idx]
            elif arr.ndim == 5 and arr.shape[1] == len(class_names):
                sv_pred = arr[0, pred_idx]
            else:
                raise ValueError(f"Unexpected shap shape: {arr.shape}")
        shap_heat = to_2d(sv_pred)

        # similarity between LIME and SHAP heatmaps
        a = lime_heat.flatten()
        b = shap_heat.flatten()
        # rank-based (spearman) for monotonic similarity
        from scipy.stats import spearmanr, pearsonr
        rho_p, _ = pearsonr(a, b)
        rho_s, _ = spearmanr(a, b)

        # 2) overlap of top-quantile masks
        thr_l = np.quantile(lime_heat, 0.90)
        thr_s = np.quantile(shap_heat, 0.90)
        m_l = lime_heat > thr_l
        m_s = shap_heat > thr_s
        inter = (m_l & m_s).sum()
        union = (m_l | m_s).sum()
        iou_top10 = float(inter / union) if union else 0.0

        # plot side-by-side
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(img); axes[0].set_title(f"Original\ntrue: {s['label_name']}"); axes[0].axis("off")

        axes[1].imshow(mark_boundaries(img / 255.0, lime_mask))
        axes[1].set_title("LIME — top +superpixels")
        axes[1].axis("off")

        vmax_l = float(np.abs(lime_heat).max() or 1.0)
        axes[2].imshow(img, alpha=0.4)
        axes[2].imshow(lime_heat, cmap="seismic", vmin=-vmax_l, vmax=vmax_l, alpha=0.6)
        axes[2].set_title("LIME heatmap")
        axes[2].axis("off")

        vmax_s = float(np.abs(shap_heat).max() or 1e-9)
        axes[3].imshow(img, alpha=0.4)
        axes[3].imshow(shap_heat, cmap="seismic", vmin=-vmax_s, vmax=vmax_s, alpha=0.6)
        axes[3].set_title("SHAP heatmap")
        axes[3].axis("off")

        ok = "OK" if pred_idx == true_idx else "MISCLASSIFIED"
        fig.suptitle(
            f"true: {s['label_name']} | pred: {class_names[pred_idx]} ({probs[pred_idx]:.3f}) | "
            f"Pearson={rho_p:+.3f}  Spearman={rho_s:+.3f}  IoU(top10%)={iou_top10:.3f}  [{ok}]",
            fontsize=12,
        )
        plt.tight_layout()
        out_path = out_dir / f"compare_{i:02d}_{s['label_name']}__pred_{class_names[pred_idx]}.png"
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

        rows.append({
            "sample_index": i,
            "image_path": s["path"],
            "true_label": s["label_name"],
            "predicted_label": class_names[pred_idx],
            "correct": pred_idx == true_idx,
            "pred_confidence": float(probs[pred_idx]),
            "pearson_lime_shap": float(rho_p),
            "spearman_lime_shap": float(rho_s),
            "iou_top10_lime_shap": iou_top10,
            "output_image": str(out_path),
        })
        print(f"  [{i+1}/{len(samples)}] {s['label_name']} -> {class_names[pred_idx]}  rho_p={rho_p:+.3f}  IoU={iou_top10:.3f}")

    # write CSV + JSON
    csv_path = out_dir / "comparison_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "comparison_summary.json", "w") as f:
        json.dump({"class_names": class_names, "rows": rows}, f, indent=2)

    # aggregate stats
    if rows:
        pearsons = [r["pearson_lime_shap"] for r in rows]
        ious = [r["iou_top10_lime_shap"] for r in rows]
        print("\n=== aggregate LIME vs SHAP agreement ===")
        print(f"  mean Pearson:  {np.mean(pearsons):+.3f}  (std {np.std(pearsons):.3f})")
        print(f"  mean IoU@10%:  {np.mean(ious):.3f}      (std {np.std(ious):.3f})")
    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
