"""Linear dynamics: the closed-form case the EKF is checked against.

An EKF given linear dynamics MUST reduce exactly to a Kalman filter, which can
be compared with the hand-written recursion. This module never imports mujoco:
the test using it asserts ``mujoco`` is not even in ``sys.modules``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from erp.core.types import Array

__all__ = ["LinearDynamics", "affine_predict"]


def affine_predict(
    A: np.ndarray,
    B: np.ndarray,
    x: np.ndarray,
    u: np.ndarray,
    x_op: np.ndarray,
    u_op: np.ndarray,
    x_next_op: np.ndarray,
) -> np.ndarray:
    """Linearised model in DEVIATIONS from (x_op, u_op)."""
    return np.asarray(x_next_op + A @ (x - x_op) + B @ (u - u_op), dtype=np.float64)


class LinearDynamics:
    """``x' = A x + B u``, ``z = C x``. Satisfies ``DiscreteDynamics``.

    The Jacobians are constant (``step`` returns ``A``, ``observe`` returns
    ``C``), so an EKF over this is exactly a KF and the comparison against the
    closed-form recursion is an equality, not a resemblance.

    Parameters
    ----------
    A: (nx, nx)   B: (nx, nu)   C: (nz, nx)
    dt:
        Nominal step. Unused in the arithmetic; present for the protocol and
        so whoever builds a ``Q`` knows which step it was built for.
    """

    def __init__(
        self,
        A: npt.ArrayLike,
        B: npt.ArrayLike | None = None,
        C: npt.ArrayLike | None = None,
        *,
        dt: float = 1.0,
    ) -> None:
        self.A: Array = np.atleast_2d(np.asarray(A, dtype=np.float64))
        if self.A.shape[0] != self.A.shape[1]:
            raise ValueError(f"A must be square, got {self.A.shape}")
        self.nx: int = int(self.A.shape[0])
        self.B: Array = (
            np.zeros((self.nx, 0)) if B is None else np.atleast_2d(np.asarray(B, dtype=np.float64))
        )
        if self.B.shape[0] != self.nx:
            raise ValueError(f"B must have {self.nx} rows, has {self.B.shape[0]}")
        self.C: Array = (
            np.eye(self.nx) if C is None else np.atleast_2d(np.asarray(C, dtype=np.float64))
        )
        if self.C.shape[1] != self.nx:
            raise ValueError(f"C must have {self.nx} columns, has {self.C.shape[1]}")
        self.nz: int = int(self.C.shape[0])
        self.nu: int = int(self.B.shape[1])
        self.dt: float = float(dt)

    def step(self, x: npt.ArrayLike, u: npt.ArrayLike) -> tuple[Array, Array]:
        """``(A x + B u, A)``. The Jacobian does not depend on ``x``."""
        x_arr = np.asarray(x, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64)
        x_next = self.A @ x_arr + (self.B @ u_arr if self.nu else 0.0)
        return np.asarray(x_next, dtype=np.float64), self.A

    def observe(self, x: npt.ArrayLike, u: npt.ArrayLike) -> tuple[Array, Array]:
        """``(C x, C)``. ``u`` is accepted and ignored: no feedthrough term."""
        z = self.C @ np.asarray(x, dtype=np.float64)
        return np.asarray(z, dtype=np.float64), self.C

    def __repr__(self) -> str:
        return f"LinearDynamics(nx={self.nx}, nz={self.nz}, nu={self.nu}, dt={self.dt})"
