"""Compile a CIFAR-100 ResNet50 with TT-XLA and validate against CPU."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PJRT_DEVICE", "TT")
os.environ.setdefault("XLA_STABLEHLO_COMPILE", "1")
os.environ.setdefault("TT_RUNTIME_ENABLE_PROGRAM_CACHE", "1")

import torch
from torch import nn
from torchvision.models import resnet50

from tenstorrent_lab.benchmark import benchmark_callable
from tenstorrent_lab.metrics import pearson_correlation, topk_overlap


def load_xla() -> tuple[Any, Any]:
    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
        import torch_xla.runtime as xr  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("Install pjrt-plugin-tt and run tt-forge-install first") from error
    return xm, xr


def build_model() -> nn.Module:
    model = resnet50(weights=None, num_classes=100)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.avgpool = nn.AvgPool2d(kernel_size=4)
    return model.eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--report", type=Path, default=Path("resnet50_tt_report.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(7)
    cpu_model = build_model()
    if args.checkpoint:
        cpu_model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))

    cpu_input = torch.randn(args.batch_size, 3, 32, 32, dtype=torch.float32)
    with torch.no_grad():
        reference = cpu_model(cpu_input)

    xm, xr = load_xla()
    xr.set_device_type("TT")
    device = xm.xla_device()

    # This ordering fixed the historical CPU/xla:0 FakeTensor mismatch.
    tt_model = build_model()
    tt_model.load_state_dict(cpu_model.state_dict())
    tt_model = tt_model.to(device=device, dtype=torch.bfloat16)
    tt_input = cpu_input.to(device=device, dtype=torch.bfloat16)
    compiled = torch.compile(tt_model, backend="tt")

    with torch.no_grad():
        actual = compiled(tt_input)
        xm.mark_step()
        actual_cpu = actual.float().cpu()

    overlap, k = topk_overlap(reference[0], actual_cpu[0], k=5)
    result = {
        "pcc": pearson_correlation(reference, actual_cpu),
        "topk_overlap": [overlap, k],
        "benchmark": benchmark_callable(
            compiled,
            tt_input,
            batch_size=args.batch_size,
            warmup=args.warmup,
            iterations=args.iterations,
            synchronize=xm.mark_step,
        ).to_dict(),
    }
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
