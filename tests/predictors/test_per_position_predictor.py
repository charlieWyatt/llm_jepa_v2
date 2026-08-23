"""Shape and behaviour tests for PerPositionPredictor.

Run on the training box before launching:
    python -m pytest tests/predictors/test_per_position_predictor.py -q
"""

import torch

from src.predictors.per_position_predictor import PerPositionPredictor


def _batch(B=2, L=16, D=32, target_positions=((3, 4, 9), (5,))):
    torch.manual_seed(0)
    context_repr = torch.randn(B, L, D)
    target_mask = torch.zeros(B, L)
    for b, positions in enumerate(target_positions):
        for p in positions:
            target_mask[b, p] = 1.0
    context_mask = (1.0 - target_mask)
    context_repr = context_repr * context_mask.unsqueeze(-1)
    return context_repr, target_mask, context_mask


def test_output_shape_and_padding():
    context_repr, target_mask, context_mask = _batch()
    model = PerPositionPredictor(hidden_dim=32, max_positions=64)
    num_targets = 3  # global max (sample 0 has 3, sample 1 has 1)
    out = model(context_repr, target_mask, context_mask, num_targets)
    assert out.shape == (2, 3, 32)
    # Sample 1 has one target: rows 1 and 2 must be zero padding.
    assert torch.all(out[1, 1:] == 0)
    # Real rows must not be zero.
    assert out[0].abs().sum() > 0 and out[1, 0].abs().sum() > 0


def test_predictions_differ_across_target_positions():
    # The point of the fix: distinct targets get distinct predictions.
    context_repr, target_mask, context_mask = _batch()
    model = PerPositionPredictor(hidden_dim=32, max_positions=64)
    out = model(context_repr, target_mask, context_mask, 3)
    p0, p1, p2 = out[0, 0], out[0, 1], out[0, 2]
    assert not torch.allclose(p0, p1, atol=1e-5)
    assert not torch.allclose(p1, p2, atol=1e-5)


def test_gradients_flow():
    context_repr, target_mask, context_mask = _batch()
    context_repr.requires_grad_(True)
    model = PerPositionPredictor(hidden_dim=32, max_positions=64)
    out = model(context_repr, target_mask, context_mask, 3)
    out.sum().backward()
    assert context_repr.grad is not None
    assert model.mask_token.grad is not None
    assert model.position_embeddings.weight.grad is not None


def test_zero_targets_returns_empty_like_simple_predictor():
    context_repr, target_mask, context_mask = _batch(target_positions=((), ()))
    model = PerPositionPredictor(hidden_dim=32, max_positions=64)
    out = model(context_repr, target_mask, context_mask, 0)
    assert out.shape == (2, 0, 32)


def test_bfloat16_dtype_passthrough():
    context_repr, target_mask, context_mask = _batch()
    model = PerPositionPredictor(hidden_dim=32, max_positions=64).to(torch.bfloat16)
    out = model(context_repr.to(torch.bfloat16), target_mask, context_mask, 3)
    assert out.dtype == torch.bfloat16
