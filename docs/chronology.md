# Experiment chronology

This timeline preserves the order in which the Tenstorrent work evolved. Dates are conversation dates, not necessarily the original file creation dates.

## October 2025 — direct TT-NN and the first compiler path

### MNIST MLP: full direct port

The starting model was a PyTorch MLP with dimensions `784→256→128→10`. The goal was explicitly end-to-end training and inference, not a forward-only demo.

The direct TT-NN design included:

- device open/close;
- BF16 tensors in TILE layout;
- `ttnn.linear` and `ttnn.relu` forward operations;
- host-side cross-entropy because no stable TT-NN CE primitive was available;
- transfer of `dL/dlogits` back to the device;
- manual backward operations with matmul, transpose, reductions and ReLU masks;
- experimental Adam state and updates on the device;
- save/load by converting parameter tensors through `ttnn.to_torch` and `ttnn.from_torch`;
- 10 training epochs in the full class requested by the user.

The bring-up exposed an API boundary that mattered more than the math: direct Python arithmetic was not interchangeable with TT-NN operations. The run failed first on:

```text
unsupported operand type(s) for /: 'ttnn.Tensor' and 'float'
```

and then on tensor/tensor division. The lesson was to express scalar and reciprocal operations through the supported TT-NN operation set and to verify optimizer primitives independently before attempting full training.

### Device lifecycle hardening

Device 0–3 probing repeatedly hung on a four-device cluster. Several script variants followed:

1. open directly;
2. probe each device in a subprocess with a timeout;
3. include probe stderr in diagnostics;
4. add retry and watchdog logic;
5. defer watchdog start until after the device successfully opened;
6. remove aggressive probing when probing itself destabilized progress;
7. guarantee synchronize/close in `finally`, plus `atexit` and signal handling.

After a reboot, device 0 opened once and the run advanced to the optimizer arithmetic failure. This distinguished hardware-access trouble from the later code-level failure.

### CIFAR-10 compiler experiment

The next route kept an already-trained PyTorch model and used `torch-ttnn` / `torch.compile(..., backend=torch_ttnn.backend)`. The user preferred headless, eval-only execution with an existing checkpoint and small script changes. CLI versions accumulated options such as:

```text
--epochs --batch-size --device-id --eval-only --log-every
--very-verbose --save-path --load-path
```

The compiler route hit two important failures:

- a backend/export failure where `export_code` was `None`;
- an `L1_SMALL` allocation failure in the conv2d halo path: an 8960-byte buffer across 56 banks could not be allocated.

The model remained viable in ordinary PyTorch, but the TT compiler path did not complete in that environment.

## December 2025–January 2026 — UNet/VGG19 operator tracing

The UNet work shifted toward manifest-driven operator validation. Important tensor contracts were recorded:

- TT-NN `conv2d` consumes NHWC activations while convolution weights remain PyTorch OIHW;
- `ttnn.prepare_conv_weights` prepares OIHW weights;
- `max_pool2d` expects an `[NHW, C]` activation view in the relevant API generation;
- group norm work used `[N, 1, H*W, C]` plus a mask;
- the available upsample path was initially nearest-neighbor;
- BatchNorm folding into convolution used transformed weights and bias before upload.

Phase 1 produced `artifacts/phase1/manifest.json` and per-record tensors. Generated PCC tests consumed paths such as `in_path`, `out_path`, parameter records, and weight/bias artifacts. `TT_TENSOR_ROOT` resolution was expanded to support either a repository root or direct tensors root.

The environment later exposed SFPI `7.13.0` under `.ttnn_runtime_artifacts/runtime/sfpi`; generated tests included `tests/test_op_pcc_unet_vgg19.py`. This remained a work-in-progress operator-validation pipeline rather than a completed end-to-end UNet result.

## April–May 2026 — TT-Forge / TT-XLA phased pipelines

The workflow moved to the current PyTorch path:

```text
PyTorch → torch.compile(backend="tt") → TT-XLA/PJRT → StableHLO → TT-MLIR → TT runtime
```

Reusable pipeline conventions emerged:

- phases run in isolated subprocesses;
- each phase owns a log and durable artifact;
- `TT_DEVICE_ID` is propagated explicitly;
- model, parameters and buffers move to the TT/XLA device before compile;
- correctness gates precede performance work;
- warmup and measurement are separate;
- inputs are regenerated for every batch configuration;
- no device is opened at import time.

### ResNet50 / CIFAR-100

The pipeline used `bootstrap.sh`, `tt_forge_common.py`, `phase_2.py` through `phase_6.py`, `pipeline.py`, and phase-5 tests. Artifacts lived under `pipeline_artifacts`.

Moving the model to `xla:0` before compilation fixed the mixed CPU/XLA FakeTensor failure. Replacing adaptive pooling with a fixed kernel (`fixed_pool_kernel=4`) avoided a zero-kernel lowering failure.

Measured correctness reached PCC `0.99997073` and Top-5 overlap `5/5`. Performance then progressed from `82.1278 images/s` in a short untraced run to `280.7395 images/s` with trace enabled, and finally a batch-sweep knee near `7751.23 images/s` at batch 32, optimization level 2, trace enabled.

### YOLOv4 / Pascal VOC

The custom model used local `model.py`, `dataset.py`, and `yolov4_voc_best_gpu.pt`; the expected class count was 20. A phase package separated CPU load, graph adaptation, compile, per-scale PCC, performance, and Tracy work.

The output contract was three raw heads. The pipeline reached valid TT-XLA output and a measured throughput knee of 88.02 FPS at 320×320, batch 4, optimization level 2. Larger combinations hit L1/SRAM allocation cliffs.

An early batch-sweep bug reused a batch-1 artifact and produced false throughput values. The corrected pipeline regenerates input and output artifacts for every shape/batch tuple.

## May 2026 — Tracy profiling and postmortems

The installed `pjrt-plugin-tt` wheel did not contain the expected capture/export server binaries in that environment. The workaround built Tenstorrent's Tracy fork and copied `capture-release` and `csvexport-release` into the plugin `bin` directory; build prerequisites included `libcapstone-dev`, `pkg-config`, and `libtbb-dev`.

Two separate trace systems were accidentally combined:

- TT runtime trace (`--enable-trace`);
- Tracy profiling with `python3 -m tracy -p -r --sync-host-device ...`.

That caused:

```text
TT_FATAL: Event Synchronization is not supported during trace capture.
```

The corrected rule is simple: use one trace mode per run. A shell-wrapper bug also used `PYTHON_BIN` as a module name and produced `ImportError: No module named python`; the corrected form invokes `${PYTHON_BIN} -m tracy` with a default executable of `python3`.

## July 2026 — consolidation

The complete history was normalized into this repository. Current official documentation was checked for the TT-XLA wheel path, `torch.compile(..., backend="tt")`, TT-Torch deprecation, direct TT-NN tensor conversion, and Tracy capture/export tooling. Historical code is marked as reconstructed where the original attachment bytes were not preserved.
