# Postmortem: YOLOv4 / Pascal VOC on TT-XLA

## Source model

- custom PyTorch YOLOv4;
- Pascal VOC 2007+2012;
- 20 classes;
- local `model.py`, `dataset.py`, and `yolov4_voc_best_gpu.pt`;
- preserved source checkpoint baseline: precision `0.0894151594`, recall `0.2111868351`, mean matched IoU `0.6206267092` (this describes the model baseline, not TT compile correctness).

## Raw-head contract

For VOC, each prediction has 25 fields: 4 box offsets, objectness, and 20 class logits.

```text
416×416:
  [B, 3, 52, 52, 25]
  [B, 3, 26, 26, 25]
  [B, 3, 13, 13, 25]

320×320:
  [B, 3, 40, 40, 25]
  [B, 3, 20, 20, 25]
  [B, 3, 10, 10, 25]
```

Per-scale PCC was validated before decoding/NMS. Host NMS was intentionally kept outside the first TT bring-up.

## Decode model

For grid cell `(cx, cy)` and anchor `(pw, ph)`:

```text
bx = sigmoid(tx) + cx
by = sigmoid(ty) + cy
bw = pw * exp(tw)
bh = ph * exp(th)
p_object = sigmoid(t_object)
p_class  = sigmoid(class_logits)
```

## Measured envelope

| Input | Batch | Optimization | Result |
| --- | ---: | ---: | --- |
| 416×416 | 2 | 1 | 46.08 FPS; 43.40 ms/batch |
| 320×320 | 4 | 2 | 88.02 FPS; 45.45 ms/batch |
| 416×416 | 2 | 2 | L1/SRAM allocation failure |
| 320×320 | 8 | 2 | L1/SRAM allocation failure |

Optimization level 2 was faster when it fit. Optimization level 1 allowed a configuration that opt2 could not place.

## Benchmark bug

The initial sweep reused a batch-1 artifact while labeling later runs with larger batch sizes. That inflated/invalidated FPS. The fix was to generate a fresh input and TT output artifact for every batch/resolution/optimization tuple, then re-run shape and PCC gates.

## Tracy interaction

TT runtime trace and Tracy synchronization cannot be enabled in the same run. Performance trace and profiling captures were separated after the runtime fatal synchronization error.

## Durable lessons

- keep raw-head validation independent of decode and NMS;
- preserve per-scale outputs;
- treat resolution, batch and optimization level as a joint memory search;
- never infer a throughput number from metadata that disagrees with the actual tensor artifact;
- record both the best-throughput configuration and the last safe higher-resolution configuration.
