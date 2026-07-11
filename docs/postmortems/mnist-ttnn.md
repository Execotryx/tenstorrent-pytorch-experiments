# Postmortem: direct TT-NN MNIST MLP

## Objective

Port the full PyTorch MLP (`784→256→128→10`) to TT-NN for both training and inference, while retaining MNIST data loading, 10 epochs, save/load, and accuracy evaluation.

## Design

- BF16 TILE tensors on device.
- `ttnn.linear` + `ttnn.relu` forward.
- Cross-entropy on host for stability.
- Host autograd computes `dL/dlogits`; the gradient returns to TT-NN.
- Manual matrix-gradient chain on device.
- Adam moments intended to remain on device.
- Clean close through `finally`, `atexit`, and Ctrl+C handling.

## What failed

The environment first spent substantial time in device-open/probe hangs. After reboot, device 0 opened and exposed the next independent failure: TT-NN tensor arithmetic did not support the Python division expressions used by Adam.

```text
unsupported operand type(s) for /: 'ttnn.Tensor' and 'float'
```

Replacing that expression exposed tensor/tensor division as the next unsupported form. The run therefore did not reach stable end-to-end training.

## Root cause

The optimizer was written as if a `ttnn.Tensor` supported PyTorch's arithmetic overload surface. Direct TT-NN is operation-level: each scalar, reciprocal, sqrt, multiply and reduction must exist in the installed operation set and accept the chosen dtype/layout/memory placement.

## Better bring-up order

1. forward-only one batch;
2. host loss and gradient transfer;
3. validate each layer gradient against PyTorch;
4. test SGD update first;
5. test Adam primitives on a tiny tensor;
6. only then join them into the epoch loop.

This would have isolated optimizer coverage before device availability and full training were entangled.

## Durable lesson

For a full training port, treat the optimizer as its own model bring-up. Host optimizer updates are an acceptable intermediate correctness boundary even when the final target is on-device training.
