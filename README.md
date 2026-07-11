# Tenstorrent PyTorch Experiments

A consolidated, evidence-aware record of hands-on PyTorch work on Tenstorrent hardware: direct TT-NN ports, `torch.compile(..., backend="tt")` pipelines, correctness validation, throughput sweeps, Tracy profiling, and the failures that shaped the final workflow.

This repository reconstructs the reusable code and preserves measured results from a long series of experiments. It deliberately separates three kinds of material:

- **Measured** — values copied from preserved run output or postmortems.
- **Reconstructed** — code rebuilt from the design and debugging history; syntax-tested here, but not re-run on Tenstorrent hardware in this repository build.
- **Current guidance** — version-sensitive setup and routing checked against Tenstorrent's official documentation in July 2026.

## What is here

| Area | Contents | Status |
| --- | --- | --- |
| TT-NN MNIST MLP | Full 784→256→128→10 forward path, hybrid host cross-entropy, manual backward/Adam design, device lifecycle | Reconstructed historical example |
| CIFAR-10 / `torch-ttnn` | Compiler-path lessons, CLI contract, `export_code` failure and L1 halo OOM | Postmortem |
| ResNet50 / CIFAR-100 | Phased TT-XLA workflow, PCC/Top-K validation, batch sweep, trace results | Measured postmortem + reusable benchmark code |
| YOLOv4 / Pascal VOC | Three-head contract, per-scale validation, throughput/OOM envelope, Tracy workflow | Measured postmortem + shape/decode utilities |
| UNet/VGG19 tracing | TT-NN tensor contracts, manifest-driven operator PCC tests, SFPI/runtime notes | Preserved work-in-progress |
| Profiling | Tracy invocation, trace-mode conflict, minimal artifact set, CSV analyzer | Reusable scripts + runbook |
| Operations | Safe open/synchronize/close patterns, subprocess isolation, failure catalog | Runbooks |

## Current recommended route

For a new PyTorch bring-up, start with TT-XLA:

```text
PyTorch
  → torch.compile(model, backend="tt")
  → PyTorch/XLA + TT-XLA/PJRT
  → StableHLO
  → TT-MLIR
  → TTNN / TT-Metal runtime
  → Tenstorrent hardware
```

Use direct TT-NN when you need explicit tensor layout, memory configuration, sharding, or operation-level control. Treat the older `torch-ttnn` / TT-Torch material here as historical context; official TT-Torch documentation marks it deprecated in favor of TT-XLA.

## Quick start (TT-XLA wheel)

The official wheel path currently uses Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pjrt-plugin-tt \
  --extra-index-url https://pypi.eng.aws.tenstorrent.com/
tt-forge-install
```

Verify hardware visibility before compiling a model:

```bash
tt-smi
python -c "import jax; print(jax.devices('tt'))"
```

The included non-`sudo` bootstrap wrapper can be invoked without changing execute bits:

```bash
bash scripts/bootstrap_tt_xla.sh
```

## Minimal compile example

```python
import os

os.environ.setdefault("PJRT_DEVICE", "TT")
os.environ.setdefault("XLA_STABLEHLO_COMPILE", "1")

import torch
import torch_xla.core.xla_model as xm

device = xm.xla_device()
model = MyModel().eval().to(device=device, dtype=torch.bfloat16)
example = torch.randn(1, 3, 224, 224, device=device, dtype=torch.bfloat16)
compiled = torch.compile(model, backend="tt")

with torch.no_grad():
    output = compiled(example)
```

The crucial ordering is model → TT/XLA device → compile, then inputs → the same device. Compiling a CPU-resident model while executing XLA inputs caused FakeTensor/Dynamo mixed-device failures in the recorded ResNet50 work.

## Selected measured results

### ResNet50 / CIFAR-100

- Correctness: PCC `0.99997073`; Top-5 overlap `5/5`.
- Phase-6, 10 iterations, optimization level 2, runtime trace disabled: `12.176 ms/iter`, `82.1278 images/s`.
- Phase-6, 100 iterations, optimization level 2, runtime trace enabled: `3.562 ms/iter`, `280.7395 images/s`.
- Batch sweep knee: batch `32`, optimization level 2, trace enabled: approximately `7751.23 images/s`; larger batches reduced throughput.

### YOLOv4 / Pascal VOC

- Native 416×416, batch 2, optimization level 1: `46.08 FPS`, `43.40 ms/batch`.
- Throughput configuration 320×320, batch 4, optimization level 2: `88.02 FPS`, `45.45 ms/batch`.
- Confirmed L1/SRAM cliffs: 416×416 batch 2 at optimization level 2; 320×320 batch 8 at optimization level 2.

See [the evidence ledger](docs/evidence-ledger.md) before comparing numbers: warmup, trace mode, input shape, batch size, and artifact freshness all matter.

## Repository map

```text
src/tenstorrent_lab/        reusable validation, benchmark and YOLO helpers
examples/ttnn_mnist/        reconstructed direct TT-NN training design
examples/tt_xla/            current compile and benchmark examples
scripts/                    bootstrap and Tracy wrappers
docs/                       architecture, chronology, failures and postmortems
tests/                      hardware-independent unit tests
```

## Validation without TT hardware

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m compileall src examples
```

Hardware-specific modules import TT packages lazily so the metrics and artifact-analysis tools remain testable on an ordinary CPU machine.

## Primary references

- [TT-XLA Getting Started](https://docs.tenstorrent.com/tt-xla/getting_started.html)
- [TT-XLA documentation](https://docs.tenstorrent.com/tt-xla/)
- [TT-NN usage guide](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/usage.html)
- [TT-NN API](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api.html)
- [TT-Torch deprecation notice](https://docs.tenstorrent.com/tt-torch/controlling.html)
- [TT-Metal Tracy profiler report](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/MetalProfiler/metal-profiler.md)

## License

MIT. See [LICENSE](LICENSE).
