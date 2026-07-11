# Architecture and route selection

## Current PyTorch route

TT-XLA is the preferred starting point for new PyTorch work:

```text
PyTorch Module
   │
   ├─ torch.compile(model, backend="tt")
   ▼
Torch FX / export and PyTorch-XLA
   ▼
StableHLO
   ▼
TT-MLIR (TTIR → TTNN dialect lowering)
   ▼
TTNN / TT-Metal runtime
   ▼
Tenstorrent device
```

TT-XLA is PJRT-based. In current official documentation, it accepts PyTorch through PyTorch/XLA and provides StableHLO graphs to TT-MLIR.

### Choose TT-XLA when

- the source model already exists in PyTorch;
- checkpoints should remain ordinary `state_dict` files;
- rapid correctness bring-up matters more than operation-level control;
- graph-level compiler optimization and partitioning are desired;
- a phased CPU-vs-TT validation pipeline is appropriate.

### Choose direct TT-NN when

- explicit layout and memory placement matter;
- sharding and core mapping need manual control;
- an unsupported graph segment must be implemented operation by operation;
- intermediate tensors and allocations must be inspected directly;
- generated TT-NN code from TT-XLA/TT-Alchemist is being customized.

### Historical routes

`torch-ttnn` / `pytorch2.0_ttnn` preserved PyTorch code through an earlier compiler backend and was used in the CIFAR-10 work. TT-Torch followed a `torch.compile` → StableHLO → TT-MLIR flow, but its official documentation now marks it deprecated and directs PyTorch users to TT-XLA.

TT-Forge-ONNX remains a practical alternate frontend when ONNX export is reliable and PyTorch/XLA lowering is not. It changes the debug surface: export compatibility and ONNX semantics become part of the pipeline.

## Tensor and memory model

Direct TT-NN work must reason about four independent attributes:

1. logical shape;
2. dtype;
3. layout (`ROW_MAJOR_LAYOUT` or `TILE_LAYOUT`);
4. memory configuration and placement (host, device DRAM, sharded/L1 arrangements).

The historical MNIST port used BF16 in TILE layout because matmul/linear operations are tile-oriented. Conversion boundaries were explicit:

```python
tt = ttnn.from_torch(
    tensor.to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=device,
)
host = ttnn.to_torch(tt)
```

The direct YOLO head plan expected neck feature maps in NHWC and per-scale convolution outputs with `A*(5+C)` channels. Decoding can stay vectorized on device, but host NMS is a sensible first bring-up boundary.

## Correctness pipeline

Every compiled model should pass gates in this order:

1. CPU reference artifact from deterministic inputs;
2. first TT output artifact from the exact same inputs;
3. shape/dtype/finite-value checks;
4. PCC (and task-specific checks such as Top-K overlap or per-head PCC);
5. only then warmup and performance measurement.

The phases must save exact input tensors. Regenerating random inputs between CPU and TT invalidates the comparison; reusing an old batch-1 input for a larger batch invalidates throughput.

## Performance pipeline

Compile time is not execution latency. A useful report records:

- hardware and device ID;
- package versions;
- input shape and batch size;
- dtype;
- compile options/optimization level;
- runtime trace and Tracy state;
- warmup count;
- measured iteration count;
- synchronization boundary;
- latency per iteration;
- examples per second;
- correctness artifact identity.

Batch size is a memory-configuration search parameter on Tenstorrent, not a monotonic throughput knob. The YOLOv4 and ResNet50 experiments both showed knees where more batching stopped helping or failed allocation.
