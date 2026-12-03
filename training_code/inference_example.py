#!/usr/bin/env python3
"""Verify reference checkpoint metrics or generate a visual overlay.

Downloads required weights and test images from Hugging Face on first run
(cached locally afterwards; no HF account needed).

Examples:

    # Print full test-set metrics
    python inference_example.py --checkpoint Hussein_mixing_4_real_377_synth.pt --dataset hussein

    # Generate an overlay for a random image
    python inference_example.py --checkpoint Hussein_mixing_4_real_377_synth.pt --dataset hussein \
        --visualize

    # Overlay for a specific image (by stem, e.g. "102")
    python inference_example.py --checkpoint Milleville_mixing_38_real_500_synth.pt --dataset milleville \
        --visualize 10737 --output my_overlay.png

Requires: torch, torchvision, numpy, pillow, huggingface_hub
Optional (for GT contours in --visualize): scipy
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from huggingface_hub import snapshot_download


# ─── Constants ──────────────────────────────────────────────────────────────────

REPO_ID = "CapPow/laforge10k-reference-models"
TARGET_H, TARGET_W = 640, 960

DATASETS = {
    "hussein": {
        "num_classes": 2,
        "class_names": ["background", "leaf"],
        "image_subdir": "Hussein_test_images",
        "mask_subdir": "Hussein_test_masks",
    },
    "milleville": {
        "num_classes": 5,
        "class_names": ["background", "plant", "scalebar", "notes", "crc"],
        "image_subdir": "plantclef_test_images",
        "mask_subdir": "plantclef_test_masks",
    },
}

CLASS_COLORS = {
    "hussein": [None, (0, 200, 0)],       # bg=none, leaf=green
    "milleville": [
        None,                                # 0: background
        (0, 200, 0),                        # 1: plant (green)
        (0, 100, 255),                      # 2: scalebar (blue)
        (255, 200, 0),                      # 3: notes (yellow)
        (220, 0, 80),                       # 4: crc (red)
    ],
}


# ─── Data retrieval ─────────────────────────────────────────────────────────────

def get_local_data(dataset: str) -> Path:
    local_dir = snapshot_download(
        repo_id=REPO_ID,
        allow_patterns=[f"{dataset}/*.pt", f"test_data/{dataset}/*"],
    )
    clear_target = Path(local_dir).parent.parent
    print(f"\n[INFO] Data cached at: {Path(local_dir).resolve()}")
    print(f"[INFO] To reclaim space, remove: rm -rf '{clear_target}'\n")
    return Path(local_dir)


# ─── Model ──────────────────────────────────────────────────────────────────────

def build_model(num_classes: int) -> nn.Module:
    model = models.segmentation.deeplabv3_resnet101(
        weights=models.segmentation.DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1,
    )
    in_ch = model.classifier[4].in_channels
    model.classifier[4] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
    return model


# ─── Transforms (inference only) ──────────────────────────────────────────────

def img_transform():
    return transforms.Compose([
        transforms.Resize((TARGET_H, TARGET_W), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def mask_transform():
    return transforms.Compose([
        transforms.Resize((TARGET_H, TARGET_W), interpolation=transforms.InterpolationMode.NEAREST),
    ])


# ─── Mask normalization (mirrors convert_mask in training) ─────────────────────

# def normalize_mask(label: np.ndarray, num_classes: int) -> np.ndarray:
#     """Convert raw pixel values to class IDs {0..num_classes-1}."""
#     if num_classes == 2:
#         # Hussein: any non-zero → foreground (1)
#         return (label > 0).astype(np.int64)
#     else:
#         # Milleville: already in 0–4 class-ID space after conversion; clamp for safety
#         label = label.astype(np.int64)
#         label[label > 4] = 0
#         return label
def normalize_mask(label: np.ndarray, num_classes: int) -> np.ndarray:
    if num_classes == 2:
        return (label > 0).astype(np.int64)
    else:
        label = label.astype(np.int64)
        # Same remap as training convert_mask for real Milleville data
        label[(label == 4) | (label == 5) | (label == 6)] = 3   # barcode/stamp/attachment → notes
        label[label == 7] = 4                                     # color_card → crc
        label[label == 8] = 0                                     # other → background
        label[label > 4] = 0                                      # safety clamp
        return label


# ─── Inference helper ──────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model: nn.Module, image_tensor: torch.Tensor, num_classes: int) -> np.ndarray:
    """Return hard prediction mask as [H, W] numpy array of class IDs."""
    out = model(image_tensor.unsqueeze(0))["out"][0].cpu()  # [C, H, W]
    if num_classes == 2:
        pred = (torch.softmax(out, dim=0)[1] > 0.5).long()
    else:
        pred = out.argmax(dim=0)
    return pred.numpy().astype(np.int64)


# ─── Metrics (mirrors validate() in training code) ─────────────────────────────

def compute_metrics(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict:
    tp = torch.zeros(num_classes)
    fp = torch.zeros(num_classes)
    fn = torch.zeros(num_classes)
    for c in range(num_classes):
        pred_c = preds == c
        target_c = labels == c
        tp[c] = (pred_c & target_c).sum().float()
        fp[c] = (pred_c & ~target_c).sum().float()
        fn[c] = (~pred_c & target_c).sum().float()

    iou_per_class = tp / (tp + fp + fn + 1e-8)
    fg_tp, fg_fp, fg_fn = tp[1:], fp[1:], fn[1:]
    miou = (fg_tp / (fg_tp + fg_fp + fg_fn + 1e-8)).mean().item()
    dice_micro = (2 * fg_tp.sum()) / (2 * fg_tp.sum() + fg_fp.sum() + fg_fn.sum() + 1e-8).item()
    dice_macro = ((2 * fg_tp) / (2 * fg_tp + fg_fp + fg_fn + 1e-8)).mean().item()

    return {"miou": miou, "dice_micro": dice_micro, "dice_macro": dice_macro, "iou_per_class": iou_per_class}


# ─── Visualization ──────────────────────────────────────────────────────────────

def make_overlay(
    image: Image.Image,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None,
    dataset: str,
) -> Image.Image:
    """Semi-transparent class-colored prediction overlay + optional GT contours."""
    base = np.array(image).astype(np.float32)
    colors = CLASS_COLORS[dataset]
    alpha = 100.0 / 255.0

    overlay = np.zeros_like(base)
    for c in range(1, len(colors)):
        if colors[c] is None:
            continue
        mask_c = (pred_mask == c).astype(np.float32)
        for ch in range(3):
            overlay[:, :, ch] += mask_c * colors[c][ch]

    blended = base * (1 - alpha) + overlay * alpha

    if gt_mask is not None:
        try:
            from scipy import ndimage
            for c in range(1, len(colors)):
                edge = ndimage.binary_erosion(gt_mask == c) ^ (gt_mask == c)
                blended[edge] = 255.0
        except ImportError:
            pass  # scipy not installed; skip GT contours

    return Image.fromarray(blended.astype(np.uint8))


# ─── Main: metrics mode ────────────────────────────────────────────────────────

def run_metrics(model, cfg, device):
    num_classes = cfg["num_classes"]
    tf_img = img_transform()
    tf_msk = mask_transform()
    image_dir = cfg["_image_dir"]
    mask_dir = cfg["_mask_dir"]

    src_files = sorted(f for f in os.listdir(image_dir) if f.endswith((".jpg", ".jpeg", ".png")))
    print(f"Evaluating {len(src_files)} test images …")

    all_preds, all_labels = [], []
    with torch.no_grad():
        for fname in src_files:
            stem = os.path.splitext(fname)[0].replace("_src", "")
            msk_match = [f for f in os.listdir(mask_dir) if f.startswith(stem + "_msk")]
            if not msk_match:
                print(f"  [WARN] no mask found for {fname}, skipping")
                continue

            img = Image.open(os.path.join(image_dir, fname)).convert("RGB")
            msk = Image.open(os.path.join(mask_dir, msk_match[0])).convert("L")

            pred = predict(model, tf_img(img).to(device), num_classes)
            label = normalize_mask(np.array(tf_msk(msk)), num_classes)

            all_preds.append(pred)
            all_labels.append(label)

            # # TEMP: per-image debug
            # pred_c = (pred == 1).sum() if num_classes == 2 else None
            # lbl_c = (label != 0).sum()
            # iou_fg = np.logical_and(pred > 0, label > 0).sum() / max(np.logical_or(pred > 0, label > 0).sum(), 1)
            # print(f"  {fname:<24} mask={msk_match[0]:<24} fg_pred={pred_c or 'n/a':>8} fg_gt={lbl_c:>8} iou_fg≈{iou_fg:.3f}")


    if not all_preds:
        print("[ERROR] No valid image/mask pairs found.")
        return None

    preds_t = torch.stack([torch.from_numpy(p) for p in all_preds])
    labels_t = torch.stack([torch.from_numpy(l) for l in all_labels])
    metrics = compute_metrics(preds_t.flatten(1), labels_t.flatten(1), num_classes)

    print(f"\n{'Metric':<24} {'Value'}")
    print("-" * 36)
    if num_classes == 2:
        print(f"{'IoU (leaf)':<24} {metrics['iou_per_class'][1]:.4f}")
    else:
        print(f"{'mIoU (foreground)':<24} {metrics['miou']:.4f}")
        for i, name in enumerate(cfg["class_names"]):
            print(f"  IoU ({name:<12})       {metrics['iou_per_class'][i]:.4f}")
    print(f"\nDICE (micro)           {metrics['dice_micro']:.4f}")
    print(f"DICE (macro)           {metrics['dice_macro']:.4f}")
    return metrics


# ─── Main: visualize mode ──────────────────────────────────────────────────────

def run_visualize(model, cfg, device, dataset, image_stem=None, output_path=None):
    num_classes = cfg["num_classes"]
    tf_img = img_transform()
    tf_msk = mask_transform()
    image_dir = cfg["_image_dir"]
    mask_dir = cfg["_mask_dir"]

    src_files = sorted(f for f in os.listdir(image_dir) if f.endswith((".jpg", ".jpeg", ".png")))

    if image_stem is not None:
        match = [f for f in src_files if image_stem in f]
        if not match:
            print(f"[ERROR] No file containing '{image_stem}' found in {image_dir}")
            return None
        chosen = match[0]
    else:
        chosen = random.choice(src_files)

    stem = os.path.splitext(chosen)[0].replace("_src", "")
    msk_match = [f for f in os.listdir(mask_dir) if f.startswith(stem + "_msk")]
    if not msk_match:
        print(f"[ERROR] No matching mask for {chosen}")
        return None

    img = Image.open(os.path.join(image_dir, chosen)).convert("RGB")
    msk = Image.open(os.path.join(mask_dir, msk_match[0])).convert("L")

    pred_full = predict(model, tf_img(img).to(device), num_classes)           # [640, 960]
    gt_raw = np.array(tf_msk(msk))                                            # [640, 960] raw values
    gt_full = normalize_mask(gt_raw, num_classes)                              # → class IDs

    # Resize prediction and GT back to native image size for clean overlay
    img_w, img_h = img.size
    pred_resized = np.array(Image.fromarray(pred_full.astype(np.uint8))
                                .resize((img_w, img_h), Image.NEAREST))
    gt_resized   = np.array(Image.fromarray(gt_full.astype(np.uint8))
                                .resize((img_w, img_h), Image.NEAREST))

    overlay_img = make_overlay(img, pred_resized, gt_resized, dataset)

    if output_path is None:
        output_path = f"{stem}_pred.png"
    overlay_img.save(output_path)
    print(f"Saved overlay → {os.path.abspath(output_path)}")
    print(f"  Source image : {chosen}")
    print(f"  Prediction   : per-pixel class IDs (1–{num_classes - 1}) over background (0)")
    print(f"  White contours: ground-truth boundaries (if scipy installed)")
    return output_path


# ─── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Verify LaForge10k reference checkpoints or generate visual overlays.",
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Checkpoint filename (e.g. 'Hussein_mixing_4_real_377_synth.pt')")
    parser.add_argument("--dataset", required=True, choices=["hussein", "milleville"])
    parser.add_argument("--visualize", nargs="?", const="__random__", default=None,
                        metavar="IMAGE_STEM",
                        help="Generate a visual overlay. Give an image stem for a specific "
                             "image, or use the flag alone for a random pick.")
    parser.add_argument("--output", default=None,
                        help="Output path for --visualize PNG (default: <stem>_pred.png in cwd)")

    args = parser.parse_args()
    cfg = DATASETS[args.dataset]
    num_classes = cfg["num_classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Dataset: {args.dataset} ({num_classes} classes)")

    # Fetch data (cached after first run)
    base_dir = get_local_data(args.dataset)
    cfg["_image_dir"] = str(base_dir / "test_data" / args.dataset / cfg["image_subdir"])
    cfg["_mask_dir"] = str(base_dir / "test_data" / args.dataset / cfg["mask_subdir"])

    # Load model
    ckpt_path = base_dir / args.dataset / args.checkpoint
    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        return
    model = build_model(num_classes).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Weights: {args.checkpoint}\n")

    # Dispatch
    if args.visualize is not None:
        stem = None if args.visualize == "__random__" else args.visualize
        run_visualize(model, cfg, device, dataset=args.dataset,
                      image_stem=stem, output_path=args.output)
    else:
        run_metrics(model, cfg, device)


if __name__ == "__main__":
    main()
