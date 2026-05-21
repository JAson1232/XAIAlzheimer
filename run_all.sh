#!/usr/bin/env bash
# End-to-end pipeline: train CNN, then run LIME, SHAP, and the side-by-side
# comparison. Re-runnable; training is skipped if a checkpoint already exists.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/combined_images}"
CKPT="$ROOT/models/best_model.pt"

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
cd "$ROOT/src"

if [[ -f "$CKPT" && "${FORCE_TRAIN:-0}" != "1" ]]; then
    echo "[skip] training — checkpoint already exists at $CKPT"
    echo "       set FORCE_TRAIN=1 to retrain"
else
    echo "[train] CNN on $DATA_ROOT"
    python train.py \
        --data-root "$DATA_ROOT" \
        --epochs "${EPOCHS:-10}" \
        --batch-size "${BATCH_SIZE:-64}" \
        --backbone "${BACKBONE:-resnet18}" \
        --num-workers "${NUM_WORKERS:-4}"
fi

echo "[plot] training curves + confusion matrix"
python plot_training.py

echo "[lime] explanations"
python explain_lime.py --data-root "$DATA_ROOT" --n-per-class "${NPC:-2}" --num-samples "${LIME_SAMPLES:-1000}"

echo "[shap] explanations"
python explain_shap.py --data-root "$DATA_ROOT" --n-per-class "${NPC:-2}" --explainer "${SHAP_EXPL:-gradient}"

echo "[compare] LIME vs SHAP"
python compare_explanations.py --data-root "$DATA_ROOT" --n-per-class "${NPC:-2}"

echo "done. Outputs under $ROOT/outputs"
