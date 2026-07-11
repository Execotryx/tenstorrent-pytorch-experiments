"""Validate raw YOLOv4/VOC head artifacts produced by CPU or TT-XLA phases."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from tenstorrent_lab.metrics import pearson_correlation
from tenstorrent_lab.yolo import validate_raw_heads


def extract_heads(payload: Any) -> list[torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("tt_output", "output", "heads"):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, (list, tuple)) or not all(isinstance(item, torch.Tensor) for item in payload):
        raise TypeError("artifact must contain a list/tuple of three tensors")
    return list(payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--pcc-threshold", type=float, default=0.99)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    heads = extract_heads(torch.load(args.artifact, map_location="cpu", weights_only=True))
    validate_raw_heads(heads, image_size=args.image_size, batch_size=args.batch_size)
    print("raw head shapes:", [tuple(head.shape) for head in heads])

    if args.reference:
        reference = extract_heads(torch.load(args.reference, map_location="cpu", weights_only=True))
        validate_raw_heads(reference, image_size=args.image_size, batch_size=args.batch_size)
        scores = [pearson_correlation(expected, actual) for expected, actual in zip(reference, heads, strict=True)]
        print("per-scale PCC:", scores)
        if min(scores) < args.pcc_threshold:
            raise SystemExit(f"minimum PCC {min(scores):.6f} < {args.pcc_threshold:.6f}")


if __name__ == "__main__":
    main()
