# Evidence ledger

This file prevents reconstructed code, measured values, and current documentation from being blended into one unsupported claim.

## Measured / preserved run results

| Workload | Preserved result | Confidence |
| --- | --- | --- |
| ResNet50 CIFAR-100 correctness | PCC `0.99997073`, Top-5 overlap `5/5` | Exact value preserved in postmortem context |
| ResNet50 short phase-6 run | 10 iterations, opt2, trace off, `12.176 ms/iter`, `82.1278 img/s`, fixed pool 4 | Exact value preserved |
| ResNet50 traced phase-6 run | 100 iterations, opt2, trace on, `3.562 ms/iter`, `280.7395 img/s`, fixed pool 4 | Exact value preserved |
| ResNet50 batch-sweep knee | batch 32, opt2, trace on, about `7751.23 img/s` | Exact latest summary preserved; earlier rounded summaries said ≈7747 |
| YOLOv4 416 performance | 416×416, batch 2, opt1, `46.08 FPS`, `43.40 ms/batch` | Exact value preserved |
| YOLOv4 throughput knee | 320×320, batch 4, opt2, `88.02 FPS`, `45.45 ms/batch` | Exact value preserved |
| YOLOv4 allocation cliffs | 416×416 bs2 opt2 and 320×320 bs8 opt2 | Configuration pairs preserved |
| YOLOv4 raw heads | 416: 52/26/13; 320: 40/20/10; shape `[B,3,S,S,25]` | Contract preserved |
| Legacy CIFAR compiler OOM | `L1_SMALL`, 8960-byte buffer across 56 banks in conv2d halo path | Exact failure detail preserved |

## Reconstructed code

- `examples/ttnn_mnist/mnist_mlp.py` rebuilds the documented full design. It is not claimed to be byte-identical to the earlier chat attachment and has not been executed on the current TT-NN API here.
- `examples/tt_xla/resnet50_cifar100.py` expresses the corrected model/device/compile ordering and fixed pooling policy. Hardware validation remains required.
- `examples/tt_xla/yolov4_contract_check.py` is a new reusable validator derived from the preserved artifact contract.
- `scripts/analyze_tracy_ops.py` consolidates the two earlier analyzer intents into a schema-tolerant utility; it is new code, not an original artifact.

## Historical artifacts referenced but not embedded

The chat history referenced these files or archives, but their original bytes were not available in this workspace:

- `ttnn_mnist_report.md`;
- `mnist_ttnn_model.pt`;
- verbose and misclassification-dump inference scripts;
- `yolov4_tt_forge_pipeline.zip`;
- `yolov4_voc_best_gpu.pt`, `model.py`, `dataset.py`;
- `phase3_tt_output.pt`, `phase4_validation_report.pt`, phase-6 JSON reports;
- `tracy_resnet50_scripts.zip` and raw Tracy CSVs.

They are described, not fabricated or committed.

## Current official facts checked in July 2026

- TT-XLA official wheel installation uses `pjrt-plugin-tt` from Tenstorrent's extra index followed by `tt-forge-install`.
- TT-XLA accepts PyTorch through PyTorch/XLA and PJRT, producing StableHLO for TT-MLIR.
- new PyTorch examples use `torch.compile(..., backend="tt")`.
- TT-Torch documentation marks TT-Torch deprecated and directs users to TT-XLA.
- TT-NN official usage demonstrates `open_device`, `from_torch(... bfloat16, TILE_LAYOUT, device=...)`, `to_torch`, and `close_device`.
- TT-Metal's profiler report documents `tracy-capture` and `tracy-csvexport`.

See the README's primary-reference links for the authoritative pages.
