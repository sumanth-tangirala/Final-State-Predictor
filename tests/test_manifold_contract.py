import unittest
from dataclasses import dataclass
from pathlib import Path
import sys

import torch


# Allow importing the sibling `flow_matching` repo without requiring installation.
_projects_dir = Path(__file__).resolve().parents[2]
_flow_matching_root = _projects_dir / "flow_matching"
if _flow_matching_root.exists():
    sys.path.insert(0, str(_flow_matching_root))


from flow_matching.utils.manifolds import Euclidean, FlatTorus, Sphere, Product, SO3  # noqa: E402


@dataclass(frozen=True)
class _ManifoldSpec:
    name: str
    manifold: object
    point_dim: int
    tangent_dim: int


class TestManifoldContract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dtype = torch.float64
        self.device = torch.device("cpu")

        # Use small dimensions so tests stay fast but still exercise vectorization.
        self.specs = [
            _ManifoldSpec("euclidean", Euclidean(), point_dim=7, tangent_dim=7),
            _ManifoldSpec("flat_torus", FlatTorus(), point_dim=5, tangent_dim=5),
            _ManifoldSpec("sphere", Sphere(), point_dim=6, tangent_dim=6),
            _ManifoldSpec("so3", SO3(), point_dim=4, tangent_dim=3),
            _ManifoldSpec(
                "product",
                Product(
                    input_dim=2 + 3 + 4,
                    manifolds=[
                        (FlatTorus(), 2),
                        (Euclidean(), 3),
                        (Sphere(), 4),
                    ],
                ),
                point_dim=2 + 3 + 4,
                tangent_dim=2 + 3 + 4,
            ),
            _ManifoldSpec(
                "product_mixed",
                Product(
                    input_dim=3 + 1 + 4,
                    manifolds=[
                        (Euclidean(), 3, 3),
                        (FlatTorus(), 1, 1),
                        (SO3(), 4, 3),
                    ],
                ),
                point_dim=3 + 1 + 4,
                tangent_dim=3 + 1 + 3,
            ),
        ]

    def _rand_x(self, spec: _ManifoldSpec, batch: int) -> torch.Tensor:
        if spec.name == "flat_torus":
            # Deliberately sample outside [0, 2π) so projx is exercised.
            x = (20.0 * torch.pi) * (torch.rand(batch, spec.point_dim, device=self.device, dtype=self.dtype) - 0.5)
            return x
        if spec.name == "so3":
            return torch.randn(batch, spec.point_dim, device=self.device, dtype=self.dtype)
        return torch.randn(batch, spec.point_dim, device=self.device, dtype=self.dtype)

    def _rand_u(self, spec: _ManifoldSpec, batch: int) -> torch.Tensor:
        return torch.randn(batch, spec.tangent_dim, device=self.device, dtype=self.dtype)

    def test_idempotence_projx(self):
        for spec in self.specs:
            with self.subTest(manifold=spec.name):
                x = self._rand_x(spec, batch=16)
                x1 = spec.manifold.projx(x)
                x2 = spec.manifold.projx(x1)
                self.assertEqual(x1.shape, x.shape)
                self.assertEqual(x2.shape, x.shape)
                self.assertTrue(torch.allclose(x2, x1, atol=1e-10, rtol=0.0))

    def test_local_consistency_log_exp(self):
        eps = 1e-4
        atol = 5e-7
        rtol = 5e-3

        for spec in self.specs:
            with self.subTest(manifold=spec.name):
                x_raw = self._rand_x(spec, batch=32)
                x = spec.manifold.projx(x_raw)
                u_raw = self._rand_u(spec, batch=32)
                u = spec.manifold.proju(x, u_raw)

                y = spec.manifold.expmap(x, eps * u)
                e = spec.manifold.logmap(x, y)

                self.assertEqual(y.shape, x.shape)
                self.assertEqual(e.shape[-1], spec.tangent_dim)
                self.assertTrue(torch.allclose(e, eps * u, atol=atol, rtol=rtol))

    def test_shape_and_broadcast_preserved(self):
        eps = 1e-4
        B, K = 8, 5

        for spec in self.specs:
            with self.subTest(manifold=spec.name):
                x_raw = self._rand_x(spec, batch=B)
                x = spec.manifold.projx(x_raw)  # (B, Dp)

                u_raw = torch.randn(B, K, spec.tangent_dim, device=self.device, dtype=self.dtype)
                u = spec.manifold.proju(x.unsqueeze(-2), u_raw)  # (B, K, Dt)

                y = spec.manifold.expmap(x.unsqueeze(-2), eps * u)  # (B, K, Dp)
                self.assertEqual(tuple(y.shape), (B, K, spec.point_dim))

                e = spec.manifold.logmap(x.unsqueeze(-2), y)  # (B, K, Dt)
                self.assertEqual(tuple(e.shape), (B, K, spec.tangent_dim))


if __name__ == "__main__":
    unittest.main()

