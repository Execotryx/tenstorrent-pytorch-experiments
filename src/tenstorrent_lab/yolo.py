"""YOLOv4 raw-head contracts used by the VOC TT-XLA bring-up."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def expected_head_shapes(
    image_size: int,
    batch_size: int,
    *,
    anchors_per_scale: int = 3,
    num_classes: int = 20,
) -> list[tuple[int, int, int, int, int]]:
    """Return coarse-to-fine YOLOv4 raw-head shapes for a square input."""

    if image_size % 32 != 0:
        raise ValueError("image_size must be divisible by 32")
    if batch_size < 1 or anchors_per_scale < 1 or num_classes < 1:
        raise ValueError("batch_size, anchors_per_scale and num_classes must be positive")

    base = image_size // 32
    fields = num_classes + 5
    return [
        (batch_size, anchors_per_scale, base * 4, base * 4, fields),
        (batch_size, anchors_per_scale, base * 2, base * 2, fields),
        (batch_size, anchors_per_scale, base, base, fields),
    ]


def validate_raw_heads(
    heads: Sequence[torch.Tensor],
    *,
    image_size: int,
    batch_size: int,
    anchors_per_scale: int = 3,
    num_classes: int = 20,
) -> None:
    """Raise ``ValueError`` when raw YOLO heads violate the preserved contract."""

    expected = expected_head_shapes(
        image_size,
        batch_size,
        anchors_per_scale=anchors_per_scale,
        num_classes=num_classes,
    )
    actual = [tuple(tensor.shape) for tensor in heads]
    if actual != expected:
        raise ValueError(f"raw-head shape mismatch: expected {expected}, got {actual}")


def decode_head(
    raw: torch.Tensor,
    anchors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode one raw head without performing NMS.

    ``raw`` must be ``[B, A, H, W, 5+C]`` and ``anchors`` must be ``[A, 2]``.
    Returned tensors are ``xy``, ``wh`` and concatenated object/class scores.
    """

    if raw.ndim != 5 or anchors.ndim != 2 or anchors.shape[1] != 2:
        raise ValueError("expected raw [B,A,H,W,5+C] and anchors [A,2]")
    if raw.shape[1] != anchors.shape[0]:
        raise ValueError("anchor count does not match raw head")

    _, _, height, width, _ = raw.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=raw.device, dtype=raw.dtype),
        torch.arange(width, device=raw.device, dtype=raw.dtype),
        indexing="ij",
    )
    grid = torch.stack((x, y), dim=-1).reshape(1, 1, height, width, 2)
    xy = torch.sigmoid(raw[..., 0:2]) + grid
    wh = torch.exp(raw[..., 2:4]) * anchors.reshape(1, -1, 1, 1, 2)
    scores = torch.sigmoid(raw[..., 4:])
    return xy, wh, scores
