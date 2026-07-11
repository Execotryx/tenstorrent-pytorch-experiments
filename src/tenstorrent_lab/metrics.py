"""Correctness metrics used by the preserved TT-XLA pipelines."""

from __future__ import annotations

import torch


def pearson_correlation(reference: torch.Tensor, actual: torch.Tensor) -> float:
    """Return Pearson correlation after flattening two equally shaped tensors.

    Constant tensors are treated explicitly: identical constants score 1.0,
    while different constants score 0.0.
    """

    if reference.shape != actual.shape:
        raise ValueError(f"shape mismatch: {reference.shape} != {actual.shape}")

    ref = reference.detach().float().reshape(-1)
    got = actual.detach().float().reshape(-1)
    ref_centered = ref - ref.mean()
    got_centered = got - got.mean()
    denominator = torch.linalg.vector_norm(ref_centered) * torch.linalg.vector_norm(got_centered)

    if denominator.item() == 0.0:
        return 1.0 if torch.equal(ref, got) else 0.0

    return float(torch.dot(ref_centered, got_centered).div(denominator).item())


def topk_overlap(reference: torch.Tensor, actual: torch.Tensor, k: int = 5) -> tuple[int, int]:
    """Return ``(intersection_size, k)`` for the top-k indices of 1-D tensors."""

    if reference.ndim != 1 or actual.ndim != 1:
        raise ValueError("topk_overlap expects 1-D tensors")
    if reference.numel() != actual.numel():
        raise ValueError("topk_overlap expects equal tensor lengths")
    if not 1 <= k <= reference.numel():
        raise ValueError(f"k must be between 1 and {reference.numel()}")

    ref_indices = set(torch.topk(reference, k).indices.tolist())
    actual_indices = set(torch.topk(actual, k).indices.tolist())
    return len(ref_indices & actual_indices), k
