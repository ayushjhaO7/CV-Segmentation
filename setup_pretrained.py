#!/usr/bin/env python3
"""
Download and setup SED pre-trained models and ADE20K-150 dataset
"""

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

def download_file(url, dest_path, desc=""):
    """Download file with progress"""
    print(f"[INFO] Downloading {desc}...")
    print(f"[INFO] URL: {url}")
    print(f"[INFO] Destination: {dest_path}")

    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"[OK] Download complete: {dest_path}")
        return True
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        return False

def extract_zip(zip_path, extract_to, desc=""):
    """Extract zip file"""
    print(f"[INFO] Extracting {desc} to {extract_to}...")

    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"[OK] Extraction complete")
        # Clean up zip file
        zip_path.unlink()
        return True
    except Exception as e:
        print(f"[ERROR] Extraction failed: {e}")
        return False

def setup_ade20k_dataset():
    """Download and extract ADE20K-150 dataset"""
    dataset_dir = Path("datasets/ADEChallengeData2016")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Check if already extracted
    if (dataset_dir / "images" / "validation").exists():
        val_images = list((dataset_dir / "images" / "validation").glob("*.jpg"))
        if len(val_images) > 1000:  # Should have ~1500 validation images
            print(f"[OK] ADE20K-150 dataset already exists ({len(val_images)} validation images)")
            return True

    # Download ADE20K
    zip_path = Path("datasets") / "ADEChallengeData2016.zip"
    url = "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"

    if not zip_path.exists():
        if not download_file(url, zip_path, "ADE20K-150 dataset (1.5GB)"):
            return False

    # Extract
    if not extract_zip(zip_path, Path("datasets"), "ADE20K-150 dataset"):
        return False

    # Prepare ADE20K-150 (create annotations)
    print("[INFO] Preparing ADE20K-150 annotations...")
    os.system("python datasets/prepare_ade20k_150.py")

    # Verify
    val_dir = dataset_dir / "images" / "validation"
    mask_dir = dataset_dir / "annotations_detectron2" / "validation"

    if val_dir.exists() and mask_dir.exists():
        val_images = list(val_dir.glob("*.jpg"))
        val_masks = list(mask_dir.glob("*.png"))
        print(f"[OK] ADE20K-150 ready: {len(val_images)} images, {len(val_masks)} masks")
        return True
    else:
        print("[ERROR] ADE20K-150 preparation failed")
        return False

def download_pretrained_model(model_name="convnextB"):
    """Download pre-trained SED model"""
    models_dir = Path("pretrained_models")
    models_dir.mkdir(exist_ok=True)

    if model_name == "convnextB":
        url = "https://drive.google.com/uc?export=download&id=1qx6zGZgSPkF6TObregRz4uzQqSRHrgUw"
        filename = "sed_convnextB.pth"
        desc = "SED ConvNeXt-B model"
    elif model_name == "convnextL":
        url = "https://drive.google.com/uc?export=download&id=1zAXE0QXy47n0cVn7j_2cSR85eqxdDGg8"
        filename = "sed_convnextL.pth"
        desc = "SED ConvNeXt-L model"
    else:
        print(f"[ERROR] Unknown model: {model_name}")
        return None

    model_path = models_dir / filename

    if model_path.exists():
        print(f"[OK] Model already exists: {model_path}")
        return str(model_path)

    print(f"[INFO] Downloading {desc}...")
    print(f"[INFO] This may take a few minutes...")

    try:
        # For Google Drive direct download
        urllib.request.urlretrieve(url, model_path)
        print(f"[OK] Model downloaded: {model_path}")
        return str(model_path)
    except Exception as e:
        print(f"[ERROR] Model download failed: {e}")
        print("[INFO] Try downloading manually from the Google Drive links in README.md")
        return None

def main():
    print("="*70)
    print("SED PRE-TRAINED MODEL & DATASET SETUP")
    print("="*70 + "\n")

    # Setup dataset
    print("Step 1: Setting up ADE20K-150 dataset")
    if not setup_ade20k_dataset():
        print("[ERROR] Dataset setup failed")
        return

    print()

    # Download model
    print("Step 2: Downloading pre-trained SED model")
    model_path = download_pretrained_model("convnextB")  # SED (B) model

    if model_path:
        print("\n" + "="*70)
        print("SETUP COMPLETE!")
        print("="*70)
        print(f"Dataset: datasets/ADEChallengeData2016/")
        print(f"Model: {model_path}")
        print("\nTo test the model, run:")
        print(f'python sed_minimal_inference.py --model-weights "{model_path}" --num-samples 50')
    else:
        print("[ERROR] Model download failed")

if __name__ == "__main__":
    main()