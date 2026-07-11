# Work in progress: UNet/VGG19 TT-NN operator tracing

This was an operator-level conversion and PCC pipeline, not a completed end-to-end benchmark.

## Preserved contracts

- activations into TT-NN conv2d: NHWC;
- convolution weights: OIHW, prepared with the TT-NN convolution weight helper;
- missing bias: attach zeros when the operation contract requires bias;
- optional BatchNorm→Conv folding before tensor upload;
- two 3×3 stride-1 padding-1 convs per block;
- max-pool activation view: `[NHW, C]` in the API used by the experiment;
- group norm view: `[N, 1, H*W, C]` plus a mask;
- initial upsample support: nearest-neighbor.

## Artifact protocol

Phase 1 emitted:

```text
artifacts/phase1/manifest.json
artifacts/phase1/tensors/*.pt
```

Each record identified input/output artifacts, parameters, and weight/bias paths. Generated tests included `tests/test_op_pcc_unet_vgg19.py` and ran one manifest record at a time before expanding coverage.

`TT_TENSOR_ROOT` path resolution had to accept either the repository root or the tensors directory. The resolver therefore tried absolute paths, repository-root joins, tensors-tail joins, and manifest-parent fallbacks.

## Runtime compiler detail

The environment contained SFPI `7.13.0` at:

```text
.ttnn_runtime_artifacts/runtime/sfpi/compiler/bin/riscv-tt-elf-g++
```

The compiler identified itself as Tenstorrent SFPI 7.13.0 / GCC 15.1.0. Missing runtime artifacts were addressed by exporting the release metadata expected by the install process before running generated pytest cases.

## Next correctness gate

Run one manifest record with `--maxfail=1`, preserve the exact input/output/parameter record, then expand only after PCC passes. Do not parallelize device-opening tests until the single-record lifecycle is stable.
