from __future__ import annotations

import unittest

try:
    import torch
except ImportError:  # pragma: no cover - dependency-free archive validation
    torch = None  # type: ignore[assignment]

if torch is not None:
    from tenstorrent_lab.metrics import pearson_correlation, topk_overlap


@unittest.skipIf(torch is None, "PyTorch is not installed")
class MetricTests(unittest.TestCase):
    def test_pearson_identical(self) -> None:
        value = torch.tensor([1.0, 2.0, 4.0, 8.0])
        self.assertAlmostEqual(pearson_correlation(value, value), 1.0, places=6)

    def test_pearson_opposite(self) -> None:
        left = torch.tensor([1.0, 2.0, 3.0])
        right = torch.tensor([3.0, 2.0, 1.0])
        self.assertAlmostEqual(pearson_correlation(left, right), -1.0, places=6)

    def test_topk_overlap(self) -> None:
        left = torch.tensor([0.0, 5.0, 4.0, 1.0])
        right = torch.tensor([0.0, 5.0, 1.0, 4.0])
        self.assertEqual(topk_overlap(left, right, 2), (1, 2))


if __name__ == "__main__":
    unittest.main()
