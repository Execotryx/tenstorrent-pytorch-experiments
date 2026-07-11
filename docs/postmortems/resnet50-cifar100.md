# Postmortem: ResNet50 on CIFAR-100 with TT-XLA

## Pipeline

The phased project used a CPU baseline, graph adaptation, TT compile/output capture, strict correctness validation, performance measurement, batch sweep, and Tracy analysis. Artifacts were stored under `pipeline_artifacts` and phases ran as isolated subprocesses.

## Correctness fixes

### Mixed device failure

Moving inputs to XLA while leaving parameters on CPU triggered Dynamo/FakeTensor errors reporting `xla:0` and CPU in the same graph. The correct sequence was:

```python
model = model.to(device=device, dtype=torch.bfloat16)
compiled = torch.compile(model, backend="tt")
inputs = inputs.to(device=device, dtype=torch.bfloat16)
```

### Pooling failure

Adaptive pooling lowered to an invalid zero kernel for the observed feature map. The pipeline replaced it with a fixed pooling kernel of 4 after modifying the CIFAR stem.

## Correctness result

```text
PCC:          0.99997073
Top-5 overlap: 5 / 5
```

## Performance results

| Configuration | Latency | Throughput |
| --- | ---: | ---: |
| 10 iterations, opt2, trace off | 12.176 ms/iter | 82.1278 img/s |
| 100 iterations, opt2, trace on | 3.562 ms/iter | 280.7395 img/s |
| batch 32, opt2, trace on | batch-dependent | ≈7751.23 img/s |

The batch-32 configuration was the throughput knee; larger batches regressed rather than scaling monotonically.

## Interpretation

The large difference between early and traced/warm-cache results demonstrates why compile, warmup, trace capture and steady-state execution must be reported separately. The peak value is not a cold-start application latency.

## Durable lessons

- correctness gates must precede tuning;
- model/device ordering is part of compilation correctness;
- fixed shapes are easier to lower and benchmark;
- report the full measurement context with every throughput value;
- batch size is constrained by both memory feasibility and schedule quality.
