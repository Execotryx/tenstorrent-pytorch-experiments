"""Historical direct TT-NN MNIST MLP reconstruction.

The original experiment targeted a complete 784→256→128→10 training and
inference path. TT-NN API details have changed across releases, so treat this
file as an operation-level design reference and validate every operator against
the installed wheel before running it.

The loss remains on the host because the experiment did not have a stable
TT-NN cross-entropy primitive. The derivative dL/dlogits is returned to the
device and the remaining backward pass is expressed with TT-NN operations.
"""

from __future__ import annotations

import argparse
import atexit
import signal
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_ttnn() -> Any:
    """Import TT-NN only when the hardware example is actually executed."""

    try:
        import ttnn  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("Install a matching TT-NN/TT-Metal wheel first") from error
    return ttnn


@dataclass
class AdamState:
    m: Any
    v: Any


class ManagedDevice:
    """Open one device and close it on normal exit, exceptions and Ctrl+C."""

    def __init__(self, device_id: int) -> None:
        self.device_id = device_id
        self.ttnn = load_ttnn()
        self.device: Any | None = None
        self._previous_handlers: dict[int, Any] = {}

    def __enter__(self) -> Any:
        self.device = self.ttnn.open_device(device_id=self.device_id)
        atexit.register(self.close)
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, self._handle_signal)
        return self.device

    def _handle_signal(self, signum: int, _frame: FrameType | None) -> None:
        self.close()
        raise KeyboardInterrupt(f"received signal {signum}")

    def close(self) -> None:
        if self.device is None:
            return
        try:
            synchronize = getattr(self.ttnn, "synchronize_device", None)
            if synchronize is not None:
                synchronize(self.device)
        finally:
            self.ttnn.close_device(self.device)
            self.device = None
            for signum, handler in self._previous_handlers.items():
                signal.signal(signum, handler)

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.close()


class TtnnMnistMlp:
    """Operation-level MLP with host CE and experimental TT-NN Adam."""

    def __init__(self, device: Any, *, seed: int = 7) -> None:
        self.ttnn = load_ttnn()
        self.device = device
        generator = torch.Generator().manual_seed(seed)

        self.parameters = {
            "w1": self._to_tt(torch.randn(784, 256, generator=generator) * (2 / 784) ** 0.5),
            "b1": self._to_tt(torch.zeros(1, 256)),
            "w2": self._to_tt(torch.randn(256, 128, generator=generator) * (2 / 256) ** 0.5),
            "b2": self._to_tt(torch.zeros(1, 128)),
            "w3": self._to_tt(torch.randn(128, 10, generator=generator) * (2 / 128) ** 0.5),
            "b3": self._to_tt(torch.zeros(1, 10)),
        }
        self.adam = {
            name: AdamState(m=self.ttnn.zeros_like(value), v=self.ttnn.zeros_like(value))
            for name, value in self.parameters.items()
        }
        self.step = 0

    def _to_tt(self, tensor: torch.Tensor) -> Any:
        return self.ttnn.from_torch(
            tensor.to(torch.bfloat16),
            dtype=self.ttnn.bfloat16,
            layout=self.ttnn.TILE_LAYOUT,
            device=self.device,
        )

    def forward(self, images: torch.Tensor) -> tuple[Any, dict[str, Any]]:
        x = self._to_tt(images.reshape(images.shape[0], -1))
        z1 = self.ttnn.linear(x, self.parameters["w1"], bias=self.parameters["b1"])
        a1 = self.ttnn.relu(z1)
        z2 = self.ttnn.linear(a1, self.parameters["w2"], bias=self.parameters["b2"])
        a2 = self.ttnn.relu(z2)
        logits = self.ttnn.linear(a2, self.parameters["w3"], bias=self.parameters["b3"])
        return logits, {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def backward(self, grad_logits: Any, cache: dict[str, Any]) -> dict[str, Any]:
        transpose = self.ttnn.transpose
        matmul = self.ttnn.matmul
        reduce_sum = self.ttnn.sum

        dw3 = matmul(transpose(cache["a2"], -2, -1), grad_logits)
        db3 = reduce_sum(grad_logits, dim=0, keepdim=True)
        da2 = matmul(grad_logits, transpose(self.parameters["w3"], -2, -1))
        dz2 = self.ttnn.multiply(da2, self.ttnn.gt(cache["z2"], 0.0))

        dw2 = matmul(transpose(cache["a1"], -2, -1), dz2)
        db2 = reduce_sum(dz2, dim=0, keepdim=True)
        da1 = matmul(dz2, transpose(self.parameters["w2"], -2, -1))
        dz1 = self.ttnn.multiply(da1, self.ttnn.gt(cache["z1"], 0.0))

        dw1 = matmul(transpose(cache["x"], -2, -1), dz1)
        db1 = reduce_sum(dz1, dim=0, keepdim=True)
        return {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w3": dw3, "b3": db3}

    def adam_step(
        self,
        gradients: dict[str, Any],
        *,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        """Experimental scalar-safe Adam update.

        The original run failed first on ``ttnn.Tensor / float`` and then on
        tensor/tensor division. This form uses TT-NN multiply and reciprocal
        explicitly, but still needs verification against the installed API.
        """

        self.step += 1
        correction1 = 1.0 / (1.0 - beta1**self.step)
        correction2 = 1.0 / (1.0 - beta2**self.step)

        for name, gradient in gradients.items():
            state = self.adam[name]
            state.m = self.ttnn.add(
                self.ttnn.multiply(state.m, beta1),
                self.ttnn.multiply(gradient, 1.0 - beta1),
            )
            squared = self.ttnn.multiply(gradient, gradient)
            state.v = self.ttnn.add(
                self.ttnn.multiply(state.v, beta2),
                self.ttnn.multiply(squared, 1.0 - beta2),
            )
            m_hat = self.ttnn.multiply(state.m, correction1)
            v_hat = self.ttnn.multiply(state.v, correction2)
            denominator = self.ttnn.add(self.ttnn.sqrt(v_hat), epsilon)
            update = self.ttnn.multiply(m_hat, self.ttnn.reciprocal(denominator))
            self.parameters[name] = self.ttnn.subtract(
                self.parameters[name],
                self.ttnn.multiply(update, learning_rate),
            )

    def train_batch(self, images: torch.Tensor, labels: torch.Tensor) -> float:
        logits_tt, cache = self.forward(images)
        logits = self.ttnn.to_torch(logits_tt).float().requires_grad_(True)
        loss = functional.cross_entropy(logits, labels)
        grad_logits = torch.autograd.grad(loss, logits)[0]
        gradients = self.backward(self._to_tt(grad_logits), cache)
        self.adam_step(gradients)
        return float(loss.item())

    def save(self, path: Path) -> None:
        state = {name: self.ttnn.to_torch(value).float().cpu() for name, value in self.parameters.items()}
        torch.save(state, path)

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.parameters = {name: self._to_tt(value) for name, value in state.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--save-path", type=Path, default=Path("mnist_ttnn_model.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loader = DataLoader(
        datasets.MNIST("data", train=True, download=True, transform=transforms.ToTensor()),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    with ManagedDevice(args.device_id) as device:
        model = TtnnMnistMlp(device)
        for epoch in range(args.epochs):
            total = 0.0
            for images, labels in loader:
                total += model.train_batch(images, labels)
            print(f"epoch={epoch + 1} mean_loss={total / len(loader):.6f}")
        model.save(args.save_path)


if __name__ == "__main__":
    main()
