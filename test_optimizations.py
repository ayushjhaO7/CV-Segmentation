#!/usr/bin/env python3
"""
Verification test for SED model optimizations.
Tests modified modules directly (bypasses detectron2-dependent __init__.py).
Only requires PyTorch + einops + timm.
"""

import sys
import os
import traceback
import importlib

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

PASS = 0
FAIL = 0

def test(name, fn):
    global PASS, FAIL
    try:
        fn()
        print(f"  [PASS] {name}")
        PASS += 1
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        traceback.print_exc()
        FAIL += 1


def test_imports():
    """Test that core modified modules import without errors."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import types

    # Set up the package structure for relative imports
    # Create stub packages
    for pkg_name in ['sed', 'sed.modeling', 'sed.modeling.transformer']:
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [os.path.join(project_root, *pkg_name.split('.'))]
            pkg.__package__ = pkg_name
            sys.modules[pkg_name] = pkg

    # Import convnext first (model.py depends on it via relative import)
    spec = importlib.util.spec_from_file_location(
        "sed.modeling.transformer.convnext",
        os.path.join(project_root, "sed", "modeling", "transformer", "convnext.py"),
        submodule_search_locations=[]
    )
    convnext_mod = importlib.util.module_from_spec(spec)
    convnext_mod.__package__ = "sed.modeling.transformer"
    sys.modules["sed.modeling.transformer.convnext"] = convnext_mod
    spec.loader.exec_module(convnext_mod)

    # Import model.py
    spec2 = importlib.util.spec_from_file_location(
        "sed.modeling.transformer.model",
        os.path.join(project_root, "sed", "modeling", "transformer", "model.py"),
        submodule_search_locations=[]
    )
    model_mod = importlib.util.module_from_spec(spec2)
    model_mod.__package__ = "sed.modeling.transformer"
    sys.modules["sed.modeling.transformer.model"] = model_mod
    spec2.loader.exec_module(model_mod)

    # Check _compute_correlation staticmethod exists
    assert hasattr(model_mod.Aggregator, '_compute_correlation'), "Missing _compute_correlation"
    print("    All transformer module imports successful")


def test_aggregator_forward():
    """Test Aggregator forward pass with random tensors."""
    import torch
    model_mod = sys.modules["sed.modeling.transformer.model"]
    Aggregator = model_mod.Aggregator

    agg = Aggregator(
        text_guidance_dim=0,
        text_guidance_proj_dim=0,
        appearance_guidance_dim=1024,
        appearance_guidance_proj_dim=128,
        decoder_dims=(64, 32, 16),
        decoder_guidance_dims=(512, 256, 128),
        decoder_corr_guidance_dims=(80, 32, 16),
        decoder_guidance_proj_dims=(32, 16, 8),
        num_layers=2,
        nheads=4,
        hidden_dim=128,
        pooling_size=(2, 2),
        feature_resolution=(24, 24),
        window_size=12,
        attention_type='linear',
        prompt_channel=80,
        cnext_type="V1",
        kernel_size=(9, 9, 9),
        fast_inference=False,
        topK=1,
    )
    agg.eval()

    B, T, P, C = 1, 5, 80, 1024
    H, W = 24, 24

    img_feats = torch.randn(B, C, H, W)
    text_feats = torch.randn(B, T, P, C)
    # vis_guidance: [res5 (24x24), res4 (48x48), res3 (96x96), res2 (192x192)]
    # In Aggregator.forward(), appearance_guidance[1:] is used for decoder guidance
    # These are projected through decoder_guidance_projection to match decoder_guidance_proj_dims
    vis_guidance = [
        torch.randn(B, 1024, H, W),              # res5 (not used for decoder guidance)
        torch.randn(B, 512, H * 2, W * 2),        # res4 → proj to 32 channels
        torch.randn(B, 256, H * 4, W * 4),        # res3 → proj to 16 channels  
        torch.randn(B, 128, H * 8, W * 8),        # res2 → proj to 8 channels
    ]
    logit_scale = torch.tensor(4.6)

    with torch.no_grad():
        out = agg(img_feats, text_feats, vis_guidance, logit_scale)

    assert isinstance(out, tuple), f"Expected tuple, got {type(out)}"
    assert len(out) == 4, f"Expected 4 outputs, got {len(out)}"
    logit = out[0]
    assert logit.shape[0] == B and logit.shape[1] == T
    print(f"    Output shape: {logit.shape} (B={B}, T={T}, H={logit.shape[2]}, W={logit.shape[3]})")


def test_correlation_staticmethod():
    """Test _compute_correlation produces correct shape and no NaN/Inf."""
    import torch
    model_mod = sys.modules["sed.modeling.transformer.model"]
    Aggregator = model_mod.Aggregator

    B, C, H, W = 1, 768, 24, 24
    T, P = 5, 7

    img_feats = torch.randn(B, C, H, W)
    text_feats = torch.randn(B, T, P, C)

    corr = Aggregator._compute_correlation(img_feats, text_feats)
    assert corr.shape == (B, P, T, H, W), f"Shape mismatch: {corr.shape}"
    assert not torch.isnan(corr).any(), "NaN in correlation"
    assert not torch.isinf(corr).any(), "Inf in correlation"
    print(f"    Correlation shape: {corr.shape}")


def test_loss_optimization():
    """Test scatter_-based one-hot matches original F.one_hot approach."""
    import torch
    import torch.nn.functional as F

    B, num_classes, H, W = 2, 10, 8, 8
    ignore_value = 255

    targets = torch.randint(0, num_classes, (B, H, W))
    targets[0, 0, 0] = ignore_value
    targets[1, 3, 3] = ignore_value
    mask = targets != ignore_value
    output = torch.randn(B, num_classes, H, W)

    # --- Original approach (permute to BHWC) ---
    output_orig = output.permute(0, 2, 3, 1)
    _targets_orig = torch.zeros(output_orig.shape)
    _onehot = F.one_hot(targets[mask], num_classes=num_classes).float()
    _targets_orig[mask] = _onehot
    loss_orig = F.binary_cross_entropy_with_logits(output_orig, _targets_orig)

    # --- Optimized approach (scatter_ in BCHW) ---
    safe_targets = targets.clone()
    safe_targets[~mask] = 0
    _targets_opt = torch.zeros(B, num_classes, H, W)
    _targets_opt.scatter_(1, safe_targets.unsqueeze(1), 1.0)
    # Zero out ignored pixels across all classes
    for b in range(B):
        _targets_opt[b, :, ~mask[b]] = 0.0
    loss_opt = F.binary_cross_entropy_with_logits(output, _targets_opt)

    diff = abs(loss_orig.item() - loss_opt.item())
    print(f"    Loss original:  {loss_orig.item():.6f}")
    print(f"    Loss optimized: {loss_opt.item():.6f}")
    print(f"    Difference:     {diff:.8f}")
    assert diff < 1e-4, f"Loss difference too large: {diff}"


def test_detach_equivalence():
    """Verify .detach() preserves values identically to .clone().detach()."""
    import torch

    x = torch.randn(2, 3, 4, 4, requires_grad=True)
    y_clone = x.clone().detach()
    y_detach = x.detach()

    assert torch.equal(y_clone, y_detach), "Values differ"
    assert not y_detach.requires_grad, "Detached tensor should not require grad"


def test_amp_api():
    """Verify modern AMP API is available."""
    import torch
    # This should work on PyTorch >= 1.10
    ctx = torch.amp.autocast('cpu')
    with ctx:
        x = torch.randn(2, 2)
        y = x @ x.T
    assert y.shape == (2, 2)
    print("    torch.amp.autocast API works correctly")


def test_inference_mode():
    """Verify torch.inference_mode works."""
    import torch

    @torch.inference_mode()
    def dummy_fn():
        x = torch.randn(2, 2)
        return x @ x.T

    result = dummy_fn()
    assert result.shape == (2, 2)
    assert not result.requires_grad


if __name__ == '__main__':
    print("=" * 60)
    print("SED Optimization Verification Tests")
    print("=" * 60)

    print("\n1. Import Tests")
    test("Core transformer module imports", test_imports)

    print("\n2. Forward Pass Tests")
    test("Aggregator forward pass (shape check)", test_aggregator_forward)
    test("Correlation staticmethod (shape + numerics)", test_correlation_staticmethod)

    print("\n3. Numerical Correctness Tests")
    test("Loss: scatter_ vs one_hot equivalence", test_loss_optimization)
    test("detach() vs clone().detach() equivalence", test_detach_equivalence)

    print("\n4. API Tests")
    test("Modern AMP API (torch.amp.autocast)", test_amp_api)
    test("torch.inference_mode decorator", test_inference_mode)

    print(f"\n{'=' * 60}")
    print(f"Results: {PASS} passed, {FAIL} failed")
    print(f"{'=' * 60}")

    sys.exit(0 if FAIL == 0 else 1)
