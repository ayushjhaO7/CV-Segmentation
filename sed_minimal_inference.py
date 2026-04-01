#!/usr/bin/env python3
"""
SED Inference Wrapper - Minimal detectron2 usage
Only loads essential components for inference, avoids full framework.

Usage:
    python sed_minimal_inference.py --model-weights path/to/model.pth --images-dir path/to/images
"""

import os
import sys
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

# Minimal detectron2 imports for SED
try:
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.checkpoint import DetectionCheckpointer
    DETECTRON2_AVAILABLE = True
except ImportError:
    print("[ERROR] detectron2 not available. Install with: pip install detectron2")
    DETECTRON2_AVAILABLE = False

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import SED config
try:
    from sed.config import add_sed_config
    SED_AVAILABLE = True
except ImportError:
    print("[ERROR] SED config not available")
    SED_AVAILABLE = False


def load_sed_model_minimal(config_path, weights_path, device='cuda'):
    """
    Load SED model with minimal detectron2 usage.
    """
    if not DETECTRON2_AVAILABLE or not SED_AVAILABLE:
        return None

    try:
        cfg = get_cfg()
        add_sed_config(cfg)
        cfg.merge_from_file(config_path)

        # Set inference mode
        cfg.MODEL.DEVICE = device
        cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON = cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON

        # Build model
        model = build_model(cfg)
        model.eval()

        # Load weights
        checkpointer = DetectionCheckpointer(model)
        checkpointer.load(weights_path)

        model = model.to(device)
        print(f"[OK] SED model loaded on {device}")
        return model, cfg

    except Exception as e:
        print(f"[ERROR] Failed to load SED model: {e}")
        return None


def preprocess_image(image_path, cfg):
    """
    Preprocess image for SED inference.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert to tensor and normalize
    img = torch.from_numpy(img).float().permute(2, 0, 1)

    # Apply pixel mean/std normalization
    pixel_mean = torch.tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1)
    pixel_std = torch.tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1)

    img = (img - pixel_mean) / pixel_std

    return img


def sed_inference(model, image_tensor, cfg, device='cuda'):
    """
    Run SED inference on preprocessed image.
    """
    try:
        with torch.no_grad():
            # Add batch dimension
            img_batch = image_tensor.unsqueeze(0).to(device)

            # Run inference
            outputs = model([{'image': img_batch}])

            # Extract segmentation prediction
            pred = outputs[0]['sem_seg']

            # Convert to numpy and get argmax
            pred = pred.argmax(dim=0).cpu().numpy()

            return pred

    except Exception as e:
        print(f"[ERROR] Inference failed: {e}")
        return None


def compute_iou(pred, gt, num_classes=150):
    """
    Compute IoU metrics.
    """
    if pred is None or gt is None:
        return None

    # Resize pred to match gt if needed
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

    pred = pred.astype(np.int32)
    gt = gt.astype(np.int32)

    iou_list = []

    for class_id in range(num_classes):
        pred_mask = (pred == class_id)
        gt_mask = (gt == class_id)

        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()

        if union == 0:
            continue

        iou = intersection / union
        iou_list.append(iou)

    if iou_list:
        miou = np.mean(iou_list)
        return {'mIoU': miou, 'iou_list': iou_list}
    else:
        return {'mIoU': 0.0, 'iou_list': []}


def load_gt_mask(mask_path):
    """Load ground truth mask."""
    try:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        return mask.astype(np.int32) if mask is not None else None
    except:
        return None


def evaluate_sed_accuracy(config_path, weights_path, images_dir, masks_dir=None, num_samples=50, device='cuda'):
    """
    Evaluate SED model accuracy.
    """
    # Load model
    model_cfg = load_sed_model_minimal(config_path, weights_path, device)
    if model_cfg is None:
        return None

    model, cfg = model_cfg

    # Get image files
    images_dir = Path(images_dir)
    if not images_dir.exists():
        print(f"[ERROR] Images directory not found: {images_dir}")
        return None

    image_files = sorted(list(images_dir.glob('**/*.jpg')) + list(images_dir.glob('**/*.png')))
    image_files = image_files[:num_samples] if num_samples else image_files

    if not image_files:
        print(f"[ERROR] No images found in {images_dir}")
        return None

    print(f"[INFO] Evaluating {len(image_files)} images...")

    all_mious = []
    successful = 0
    failed = 0

    for img_path in tqdm(image_files, desc="SED Inference"):
        try:
            # Preprocess image
            img_tensor = preprocess_image(img_path, cfg)
            if img_tensor is None:
                failed += 1
                continue

            # Run SED inference
            pred = sed_inference(model, img_tensor, cfg, device)
            if pred is None:
                failed += 1
                continue

            # Load ground truth if available
            if masks_dir:
                mask_path = Path(masks_dir) / (img_path.stem + '.png')
                gt = load_gt_mask(mask_path)

                if gt is not None:
                    metrics = compute_iou(pred, gt)
                    if metrics and metrics['mIoU'] > 0:
                        all_mious.append(metrics['mIoU'])
                        successful += 1
                    else:
                        successful += 1
                else:
                    successful += 1
            else:
                successful += 1

        except Exception as e:
            print(f"[ERROR] Failed on {img_path.name}: {e}")
            failed += 1

    # Results
    print(f"\n{'='*70}")
    print("SED MODEL EVALUATION RESULTS")
    print(f"{'='*70}\n")

    print(f"Model: {Path(weights_path).name}")
    print(f"Config: {Path(config_path).name}")
    print(f"Device: {device}")
    print(f"Images: {successful}/{len(image_files)} processed")
    print(f"Failed: {failed}")

    if all_mious:
        mIoU = np.mean(all_mious)
        std = np.std(all_mious)

        print(f"\nAccuracy Metrics:")
        print(f"  mIoU (mean): {mIoU:.4f}")
        print(f"  mIoU (std): {std:.4f}")
        print(f"  Min: {np.min(all_mious):.4f}")
        print(f"  Max: {np.max(all_mious):.4f}")

        return {
            'mIoU': float(mIoU),
            'mIoU_std': float(std),
            'num_samples': successful,
            'failed': failed,
            'model': str(weights_path),
            'config': str(config_path)
        }
    else:
        print("\n[WARN] No valid metrics computed")
        return None


def main():
    parser = argparse.ArgumentParser(description='SED Model Accuracy Evaluation')
    parser.add_argument('--config', type=str, default='configs/convnextB_768.yaml',
                       help='Path to SED config file')
    parser.add_argument('--model-weights', type=str, required=True,
                       help='Path to SED model weights')
    parser.add_argument('--images-dir', type=str, default='datasets/ADEChallengeData2016/images/validation',
                       help='Path to validation images')
    parser.add_argument('--masks-dir', type=str, default='datasets/ADEChallengeData2016/annotations_detectron2/validation',
                       help='Path to ground truth masks')
    parser.add_argument('--num-samples', type=int, default=50,
                       help='Number of images to test')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to run inference on')

    args = parser.parse_args()

    print("\n" + "="*70)
    print("SED MODEL ACCURACY EVALUATION")
    print("="*70 + "\n")

    # Check requirements
    if not DETECTRON2_AVAILABLE:
        print("[ERROR] detectron2 required. Install with: pip install detectron2")
        return

    if not SED_AVAILABLE:
        print("[ERROR] SED config not available")
        return

    if not os.path.exists(args.config):
        print(f"[ERROR] Config file not found: {args.config}")
        return

    if not os.path.exists(args.model_weights):
        print(f"[ERROR] Model weights not found: {args.model_weights}")
        return

    # Run evaluation
    results = evaluate_sed_accuracy(
        config_path=args.config,
        weights_path=args.model_weights,
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        num_samples=args.num_samples,
        device=args.device
    )

    if results:
        print(f"\n[OK] Results saved to sed_results.json")
        with open('sed_results.json', 'w') as f:
            json.dump(results, f, indent=2)

    print("="*70 + "\n")


if __name__ == '__main__':
    main()