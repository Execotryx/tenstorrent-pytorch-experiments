# Failure catalog

| Symptom | Layer | Cause / interpretation | Corrective action |
| --- | --- | --- | --- |
| Device open/probe hangs on IDs 0–3 | driver/runtime/device | Device or firmware not reaching an openable state; repeated probes add noise | Explicit device ID, isolated owner process, bounded open, TT-SMI inspection/reset, reboot when required |
| `ttnn.Tensor / float` unsupported | TT-NN Python API | Python operator not implemented for tensor/scalar pair | Use supported `ttnn.multiply` with reciprocal scalar or a documented scalar op |
| TT-NN tensor/tensor division unsupported | TT-NN op coverage | Optimizer expression used an unavailable overload | Compose with `ttnn.reciprocal` + multiply, or keep optimizer state/update on host until primitives are verified |
| `export_code` is `None` | legacy `torch-ttnn` compiler | Backend/export path failed before valid generated code existed | Enable verbose compiler output, reduce to minimal graph, verify package compatibility; prefer current TT-XLA for new work |
| `L1_SMALL` OOM, 8960 bytes across 56 banks | TT-NN conv2d halo memory | Requested halo/small-buffer allocation did not fit the selected memory configuration | Reduce batch/shape, change sharding/memory config, simplify graph, inspect per-op allocation |
| FakeTensor reports `xla:0` and CPU | TorchDynamo/PyTorch-XLA | Model parameters/buffers stayed on CPU while inputs were XLA | Move model to TT/XLA device before `torch.compile`; move inputs to same device |
| Adaptive pooling kernel becomes zero | lowering/shape adaptation | Dynamic/adaptive pooling lowered to an invalid fixed kernel | Replace with a known fixed pooling kernel after inspecting feature-map shape (`4` in the preserved CIFAR-100 run) |
| `torchvision::nms` missing | Python package ABI/version | Torch and torchvision builds are incompatible | Install matching versions; keep early YOLO bring-up at raw-head output and host NMS |
| Larger YOLO batches fail L1 allocation | runtime SRAM/L1 | Optimization-level memory plan crosses a hard on-chip allocation cliff | Sweep batch, resolution and optimization level as a joint grid; keep last passing artifact |
| False high FPS from batch sweep | benchmark design | Batch-1 input/output artifact was reused for later batch sizes | Generate and validate fresh artifacts per configuration |
| `ImportError: No module named python` in Tracy wrapper | shell wrapper | `PYTHON_BIN` was passed as a module to `-m` | Execute `${PYTHON_BIN} -m tracy ...`; default to `python3` |
| `Event Synchronization is not supported during trace capture` | runtime trace/Tracy interaction | TT runtime trace and Tracy sync were enabled together | Use exactly one trace mode per run |
| Tracy capture/csvexport binaries missing | wheel packaging/environment | Installed plugin wheel lacked server binaries expected by wrapper | Build Tenstorrent Tracy tools or use TT-Metal profiler binaries; record paths explicitly |
| Generated PCC test cannot resolve tensor paths | artifact plumbing | Manifest paths were interpreted relative to the wrong root | Resolve absolute → `TT_TENSOR_ROOT` repo → tensors-root tail → manifest parents |
| SFPI compiler not found in generated test | runtime artifact install | SFPI release metadata/artifacts were not installed/exported | Export the release manifest expected by the installer and verify `.ttnn_runtime_artifacts/runtime/sfpi` before pytest |

## Debugging order

Do not change five variables at once. Classify the first failure into:

1. environment/import;
2. device visibility/open;
3. export/compile;
4. correctness;
5. memory allocation;
6. performance/profiling.

Preserve the first failing configuration and its artifacts before trying the next workaround.
