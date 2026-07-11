# Postmortem: CIFAR-10 through the legacy PyTorch→TT-NN compiler

## Objective

Run an already-trained CIFAR-10 CNN checkpoint headlessly on Tenstorrent with minimal PyTorch code changes. CUDA-only AMP and Streamlit concerns were removed; eval-only inference, verbosity, tracing, checkpoint paths and device selection were exposed through CLI flags.

## Lifecycle contract

The compiler script opened a selected TT device, set the default device, compiled the model, synchronized, and closed in `finally`. The user explicitly required release on exceptions and `KeyboardInterrupt`.

## Failures

### Export/backend failure

The backend produced a `NoneType`/`export_code` failure before a valid compiled artifact was available. This indicated a compiler/export problem, not model accuracy.

### Conv2d halo allocation

A later attempt reached the runtime but failed allocating an `L1_SMALL` buffer of 8960 bytes across 56 banks in the conv2d halo path.

## Outcome

The TT compiler run was abandoned for this model/environment; the ordinary PyTorch implementation remained usable. The later TT-XLA phased pipeline improved the diagnostic structure by separating compile, correctness and performance artifacts.

## Durable lessons

- existing checkpoints should not be converted unless a frontend specifically requires it;
- compile and runtime-memory failures need different artifacts;
- a small numeric allocation can still fail when bank/shard/layout constraints make placement impossible;
- current new work should begin with TT-XLA rather than the deprecated/legacy path.
