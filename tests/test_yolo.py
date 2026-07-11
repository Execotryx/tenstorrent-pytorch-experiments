from __future__ import annotations

import unittest

try:
    import torch
except ImportError:  # pragma: no cover - dependency-free archive validation
    torch = None  # type: ignore[assignment]

if torch is not None:
    from tenstorrent_lab.yolo import decode_head, expected_head_shapes, validate_raw_heads


@unittest.skipIf(torch is None, "PyTorch is not installed")
class YoloContractTests(unittest.TestCase):
    def test_voc_416_shapes(self) -> None:
        self.assertEqual(
            expected_head_shapes(416, 2),
            [(2, 3, 52, 52, 25), (2, 3, 26, 26, 25), (2, 3, 13, 13, 25)],
        )

    def test_voc_320_shapes(self) -> None:
        heads = [torch.zeros(shape) for shape in expected_head_shapes(320, 1)]
        validate_raw_heads(heads, image_size=320, batch_size=1)

    def test_decode_head_shapes(self) -> None:
        raw = torch.zeros(1, 3, 13, 13, 25)
        anchors = torch.tensor([[12.0, 16.0], [19.0, 36.0], [40.0, 28.0]])
        xy, wh, scores = decode_head(raw, anchors)
        self.assertEqual(tuple(xy.shape), (1, 3, 13, 13, 2))
        self.assertEqual(tuple(wh.shape), (1, 3, 13, 13, 2))
        self.assertEqual(tuple(scores.shape), (1, 3, 13, 13, 21))


if __name__ == "__main__":
    unittest.main()
