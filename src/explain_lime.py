from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import mark_boundaries

from explain_utils import (
    ROOT,
    load_checkpoint,
    load_image_as_uint8,
    make_predict_fn,
    pick_test_samples,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "best_model.pt"))
    ap.add_argument("--data-root", default=str(ROOT / "data" / "combined_images"))
    ap.add_argument("--n-per-class", type=int, default=2)
    ap.add_argument("--num-samples", type=int, default=1000,
                    help="LIME perturbation samples")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "lime"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    model, class_names, _ = load_checkpoint(args.ckpt, device)
    predict_fn = make_predict_fn(model, device, batch_size=64)

    samples = pick_test_samples(args.data_root, class_names, n_per_class=args.n_per_class, seed=args.seed)
    print(f"will explain {len(samples)} samples")

    explainer = LimeImageExplainer()
    records = []

    for i, s in enumerate(samples):
        img = load_image_as_uint8(s["path"])
        # ask model for predicted class to explain it
        probs = predict_fn(img[None])[0]
        pred_idx = int(np.argmax(probs))
        pred_conf = float(probs[pred_idx])
        true_idx = s["label_idx"]

        explanation = explainer.explain_instance(
            img,
            classifier_fn=predict_fn,
            top_labels=4,
            hide_color=0,
            num_samples=args.num_samples,
            random_seed=args.seed,
        )

        # positive contributions only — regions that push toward predicted class
        temp_pos, mask_pos = explanation.get_image_and_mask(
            label=pred_idx,
            positive_only=True,
            num_features=10,
            hide_rest=False,
        )
        # positive + negative — green=supports class, red=against
        temp_pn, mask_pn = explanation.get_image_and_mask(
            label=pred_idx,
            positive_only=False,
            num_features=10,
            hide_rest=False,
        )

        # heatmap of feature weights
        local_exp = dict(explanation.local_exp[pred_idx])
        seg = explanation.segments
        heatmap = np.vectorize(lambda s_id: local_exp.get(s_id, 0.0))(seg)

        # plot 4-panel figure
        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        axes[0].imshow(img)
        axes[0].set_title(f"Original\ntrue: {s['label_name']}")
        axes[0].axis("off")

        axes[1].imshow(mark_boundaries(temp_pos / 255.0, mask_pos))
        axes[1].set_title(f"LIME — supports '{class_names[pred_idx]}'\n(top 10 superpixels)")
        axes[1].axis("off")

        axes[2].imshow(mark_boundaries(temp_pn / 255.0, mask_pn))
        axes[2].set_title("LIME — green: pro / red: con")
        axes[2].axis("off")

        vmax = float(np.abs(heatmap).max() or 1.0)
        im_hm = axes[3].imshow(heatmap, cmap="seismic", vmin=-vmax, vmax=vmax)
        axes[3].set_title("LIME — superpixel weights")
        axes[3].axis("off")
        plt.colorbar(im_hm, ax=axes[3], fraction=0.046, pad=0.04)

        ok = "OK" if pred_idx == true_idx else "MISCLASSIFIED"
        fig.suptitle(
            f"LIME — true: {s['label_name']} | pred: {class_names[pred_idx]} ({pred_conf:.3f}) | {ok}",
            fontsize=14,
        )
        plt.tight_layout()
        out_path = out_dir / f"lime_{i:02d}_{s['label_name']}__pred_{class_names[pred_idx]}.png"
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
            "all_class_probs": {class_names[j]: float(p) for j, p in enumerate(probs)},
            "n_segments": int(seg.max() + 1),
            "top_positive_superpixels": [
                {"segment_id": int(s_id), "weight": float(w)}
                for s_id, w in sorted(local_exp.items(), key=lambda kv: -kv[1])[:10]
            ],
            "top_negative_superpixels": [
                {"segment_id": int(s_id), "weight": float(w)}
                for s_id, w in sorted(local_exp.items(), key=lambda kv: kv[1])[:10]
            ],
            "output_image": str(out_path),
        })
        print(f"  [{i+1}/{len(samples)}] {s['label_name']} -> {class_names[pred_idx]} ({pred_conf:.3f})  [{ok}]")

    summary_path = out_dir / "lime_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"class_names": class_names, "explanations": records}, f, indent=2)
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
