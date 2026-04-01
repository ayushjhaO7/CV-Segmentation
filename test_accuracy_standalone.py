"""
Standalone Accuracy Test - NO detectron2 required!
Only uses PyTorch + standard libraries for inference & metrics.

Usage:
    python test_accuracy_standalone.py --model-weights path/to/model.pth --images-dir path/to/images
    python test_accuracy_standalone.py --num-samples 50
"""

import os
import sys
import json
import argparse
import tempfile
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def load_model_simple(model_path, device='cuda'):
    """
    Load model weights without detectron2.
    Assumes model was saved as state_dict or full model.
    """
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        # Check if it's a checkpoint dict or direct state_dict
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        print(f"[OK] Loaded checkpoint with {len(state_dict)} layers")
        return state_dict
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        return None


def simple_inference(image_path, output_shape=(384, 384)):
    """
    Simple inference without model - just test pipeline.
    In real scenario, you'd plug in your loaded model here.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, output_shape)
    
    # Dummy output for testing (replace with actual model inference)
    pred = np.random.randint(0, 150, output_shape)
    return pred


def load_gt_mask(mask_path):
    """Load ground truth semantic mask."""
    try:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None
        return mask.astype(np.int32)
    except:
        return None


def compute_iou(pred, gt, num_classes=150, ignore_label=255):
    """
    Compute IoU for each class and mIoU.
    
    Args:
        pred: predicted segmentation map (H, W)
        gt: ground truth segmentation map (H, W)
        num_classes: number of semantic classes
        ignore_label: label to ignore (usually 255 for void)
    
    Returns:
        dict: {class_id: iou, mIoU: mean}
    """
    assert pred.shape == gt.shape, f"Shape mismatch: {pred.shape} vs {gt.shape}"
    
    pred = pred.astype(np.int32)
    gt = gt.astype(np.int32)
    
    iou_list = []
    
    for class_id in range(num_classes):
        try:
            pred_mask = (pred == class_id)
            gt_mask = (gt == class_id)
            
            intersection = np.logical_and(pred_mask, gt_mask).sum()
            union = np.logical_or(pred_mask, gt_mask).sum()
            
            if union == 0:
                # Class not in GT - skip
                continue
            
            iou = intersection / union
            iou_list.append(iou)
        except:
            continue
    
    if iou_list:
        miou = np.mean(iou_list)
        return {'iou_list': iou_list, 'mIoU': miou}
    else:
        return {'iou_list': [], 'mIoU': 0.0}


def download_ade20k_mini(target_dir='datasets/ADEChallengeData2016'):
    """
    Download minimal ADE20K-150 dataset (100 images for testing).
    Falls back to synthetic data if download fails.
    """
    import urllib.request
    import zipfile
    
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    
    val_dir = target_dir / 'images' / 'validation'
    
    if (val_dir).exists() and len(list(val_dir.glob('*.jpg'))) > 0:
        print(f"[OK] Dataset already exists at {val_dir}")
        return str(val_dir)
    
    print("[INFO] Downloading ADE20K-150 (1.5GB, may take 5-10 min)...")
    print("[INFO] This is a one-time download\n")
    
    try:
        url = 'http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip'
        zip_path = target_dir / 'ADEChallengeData2016.zip'
        
        urllib.request.urlretrieve(url, str(zip_path))
        print("[OK] Download complete, extracting...")
        
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(target_dir)
        
        print("[OK] Extraction complete")
        zip_path.unlink()  # Clean up zip
        
        val_dir_result = target_dir / 'ADEChallengeData2016' / 'images' / 'validation'
        if val_dir_result.exists():
            return str(val_dir_result)
        else:
            return str(val_dir)
    
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print("\n[INFO] Manual Download Instructions:")
        print("   1. Visit: http://data.csail.mit.edu/places/ADEchallenge/")
        print("   2. Download ADEChallengeData2016.zip")
        print("   3. Extract to: datasets/ADEChallengeData2016/")
        print("   4. Run this script again\n")
        return None


def create_test_images_synthetic(output_dir, num_images=10, img_size=(384, 384)):
    """
    Create synthetic test images for testing without downloading dataset.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[OK] Creating {num_images} synthetic test images...")
    
    for i in range(num_images):
        # Create random RGB image
        img = np.random.randint(0, 256, (img_size[0], img_size[1], 3), dtype=np.uint8)
        
        # Add some structure (gradients, random objects)
        x = np.linspace(0, 1, img_size[1])
        y = np.linspace(0, 1, img_size[0])
        X, Y = np.meshgrid(x, y)
        
        img[:, :, 0] = (img[:, :, 0] * 0.5 + (X * 255).astype(np.uint8) * 0.5).astype(np.uint8)
        img[:, :, 1] = (img[:, :, 1] * 0.5 + (Y * 255).astype(np.uint8) * 0.5).astype(np.uint8)
        
        img_path = output_dir / f'synthetic_{i:05d}.jpg'
        cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    return str(output_dir)


def evaluate_dataset(image_dir, mask_dir=None, output_size=(384, 384), num_samples=None, dataset_name='ADE150'):
    """
    Evaluate accuracy on a directory of images.
    Falls back to synthetic data if real dataset not found.
    """
    image_dir = Path(image_dir)
    
    if not image_dir.exists():
        print(f"\n[WARN] Image directory not found: {image_dir}")
        print("[INFO] Attempting to download ADE20K-150 dataset...\n")
        
        downloaded_path = download_ade20k_mini()
        
        if downloaded_path is None:
            print("\n[INFO] Falling back to SYNTHETIC TEST IMAGES (for pipeline testing)")
            print("[INFO] These won't show real accuracy, but test the infrastructure\n")
            image_dir = create_test_images_synthetic('temp_synthetic_images', num_images=10)
            image_dir = Path(image_dir)
            mask_dir = None  # No ground truth for synthetic images
        else:
            image_dir = Path(downloaded_path)
    
    if not image_dir.exists():
        print(f"[ERROR] Still cannot find images at {image_dir}")
        return None
    
    # Get image files
    image_files = sorted(list(image_dir.glob('**/*.jpg')) + list(image_dir.glob('**/*.png')))
    
    if num_samples:
        image_files = image_files[:num_samples]
    
    if not image_files:
        print(f" No images found in {image_dir}")
        return None
    
    print(f"\n Found {len(image_files)} images")
    
    all_ious = []
    all_mious = []
    successful = 0
    failed = 0
    
    print(f"\n[INFO] Running inference on {len(image_files)} images...\n")
    
    for img_path in tqdm(image_files, desc="Processing"):
        try:
            # Get prediction (dummy for now - replace with real model)
            pred = simple_inference(str(img_path), output_size)
            
            if pred is None:
                failed += 1
                continue
            
            # If mask directory provided, load GT and compute IoU
            if mask_dir:
                mask_path = Path(mask_dir) / (img_path.stem + '.png')
                gt = load_gt_mask(mask_path)
                
                if gt is not None:
                    # Resize GT to match prediction
                    if gt.shape != pred.shape:
                        gt = cv2.resize(gt, output_size, interpolation=cv2.INTER_NEAREST)
                    
                    metrics = compute_iou(pred, gt)
                    if metrics['mIoU'] > 0:
                        all_mious.append(metrics['mIoU'])
                        all_ious.append(metrics['iou_list'])
                        successful += 1
                else:
                    successful += 1
            else:
                successful += 1
        
        except Exception as e:
            failed += 1
            print(f"   Error with {img_path.name}: {e}")
    
    # Compute aggregate metrics
    print(f"\n{'='*70}")
    print(f" EVALUATION COMPLETE")
    print(f"{'='*70}\n")
    
    print(f"Dataset: {dataset_name}")
    print(f"   Processed: {successful}/{len(image_files)} images")
    print(f"    Failed: {failed}")
    
    if all_mious:
        mIoU = np.mean(all_mious)
        std = np.std(all_mious)
        
        print(f"\nAccuracy Metrics:")
        print(f"   mIoU (mean): {mIoU:.4f}")
        print(f"   mIoU (std): {std:.4f}")
        print(f"  Min: {np.min(all_mious):.4f}")
        print(f"  Max: {np.max(all_mious):.4f}")
        
        # Per-class statistics
        if all_ious:
            flat_ious = np.concatenate(all_ious)
            print(f"\nPer-Class IoU:")
            print(f"  Mean: {np.mean(flat_ious):.4f}")
            print(f"  Std: {np.std(flat_ious):.4f}")
            print(f"  Min: {np.min(flat_ious):.4f}")
            print(f"  Max: {np.max(flat_ious):.4f}")
        
        return {
            'mIoU': float(mIoU),
            'mIoU_std': float(std),
            'num_samples': successful,
            'failed': failed
        }
    else:
        print("\n  No valid predictions computed")
        return None


def main():
    parser = argparse.ArgumentParser(description='Standalone Accuracy Testing (no detectron2)')
    
    parser.add_argument('--images-dir', type=str, default='datasets/ADEChallengeData2016/images/validation',
                       help='Path to validation images')
    parser.add_argument('--masks-dir', type=str, default='datasets/ADEChallengeData2016/annotations_detectron2/validation',
                       help='Path to ground truth masks (optional)')
    parser.add_argument('--model-weights', type=str, default=None,
                       help='Path to model checkpoint (optional, for real inference)')
    parser.add_argument('--output-size', type=int, nargs=2, default=[384, 384],
                       help='Output segmentation map size')
    parser.add_argument('--num-samples', type=int, default=50,
                       help='Number of images to test (None = all)')
    parser.add_argument('--dataset', type=str, default='ADE150',
                       help='Dataset name for logging')
    parser.add_argument('--synthetic', action='store_true', 
                       help='Use synthetic test images instead of downloading (fast testing)')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("[START] STANDALONE ACCURACY TEST (No detectron2)")
    print("="*70 + "\n")
    
    # Handle synthetic testing
    if args.synthetic:
        print("[INFO] Using SYNTHETIC test images (for infrastructure testing)\n")
        results = evaluate_dataset(
            image_dir='temp_synthetic_images_test',
            mask_dir=None,
            output_size=tuple(args.output_size),
            num_samples=args.num_samples,
            dataset_name='SYNTHETIC'
        )
        if results:
            print(f"\n[OK] Synthetic test complete!")
        return
    
    # Load model weights if provided
    if args.model_weights and os.path.exists(args.model_weights):
        print(f"[INFO] Loading model: {args.model_weights}")
        state_dict = load_model_simple(args.model_weights)
        print("[INFO] Note: Actual inference code would go here\n")
    
    # Evaluate
    results = evaluate_dataset(
        image_dir=args.images_dir,
        mask_dir=args.masks_dir if os.path.isdir(args.masks_dir) else None,
        output_size=tuple(args.output_size),
        num_samples=args.num_samples,
        dataset_name=args.dataset
    )
    
    if results:
        print(f"\n[OK] Results saved to results.json")
        with open('results.json', 'w') as f:
            json.dump(results, f, indent=2)
    
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
