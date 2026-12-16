"""EKF over ``DiscreteDynamics``. Joseph-form update. BLIND to the control."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from erp.core.linalg import make_spd
from erp.core.types import Array
from erp.models.base import DiscreteDynamics

__all__ = ["EKF"]


class EKF:
    """EKF with f/F/h/H from a ``DiscreteDynamics``. Joseph form. BLIND to the control.

    It holds no ``MjModel``: it talks to the ``erp.models.base`` protocol, so the
    same filter runs over MuJoCo (``erp.sim.dynamics``) or over linear dynamics
    (``erp.models.linear``). The latter is what allows comparing it against a
    closed-form Kalman filter, the real evidence that the arithmetic is right.

    BLIND, PERMANENTLY (a project decision). ``self.u_blind`` is the ONLY control
    it ever writes: allocated once, at zero, and passed to both ``step`` and
    ``observe``. No method takes a ``u`` parameter; the guarantee is that there
    is nowhere to put a control, and a test asserts it by signature. Whether
    that is sound depends on the model: the blind model turns the activation
    into a random walk (estimated in place of the command), whereas the plant
    model decays it to zero. The plant generates truth; the filter never runs
    on it.

    Parameters
    ----------
    x0: (nx,)        initial state
    P0: (nx, nx)     initial covariance
    Q:  (nx, nx)     process noise, valid at the ``dyn.dt`` it was built for
    R:  (nz, nz)     measurement noise over the FULL observation; the default
                     when ``update`` is not given a per-measurement ``R``.
    dyn:             the dynamics, ``MujocoDynamics`` or ``LinearDynamics``.

    Attributes
    ----------
    huber: float | None
        None (default): the plain update, bit for bit. With k > 0, a channel
        whose innovation exceeds k sigma of ITS OWN S (diagonal of
        ``H P H^T + R``) enters with its ``R`` inflated to exactly k sigma
        (Huber): down-weighted, not discarded, for that update only. Why
        (measured 2026-12-14, real session ``20261214-163650``): one off-plane
        gyro spike, -1.54 rad/s against a nominal sigma of 0.005, entered as
        300 sigma and one update threw link1 20 degrees; with the activation
        uncertain the accelerometers could not pull it back. Replayed with
        k = 3: joint error 7.85 -> 2.74 deg RMS, max 28 -> 8.1 deg. With k the
        NIS returned by ``update`` is that of the APPLIED update (inflated
        ``R``); ``n_robust`` counts the inflated channels.
    """

    def __init__(
        self,
        x0: npt.ArrayLike,
        P0: npt.ArrayLike,
        Q: npt.ArrayLike,
        R: npt.ArrayLike,
        dyn: DiscreteDynamics,
    ) -> None:
        self.x: Array = np.asarray(x0, dtype=np.float64).copy()
        self.P: Array = make_spd(np.asarray(P0, dtype=np.float64))
        self.Q: Array = np.asarray(Q, dtype=np.float64)
        self.R: Array = np.asarray(R, dtype=np.float64)
        self.dyn = dyn
        if self.x.size != dyn.nx:
            raise ValueError(f"x0 has {self.x.size} elements, the dynamics expects {dyn.nx}")
        # The only control the filter ever sees. Allocated once, at zero, forever.
        self.u_blind: Array = np.zeros(dyn.nu)
        self.huber: float | None = None
        self.n_robust = 0

    def predict(self) -> None:
        """t_k -> t_{k+1}, one step of ``dyn.dt``.

        ``F`` comes from the SAME point as ``x_next`` (the x before the step),
        which is why both come from a single ``step`` call.
        """
        x_next, F = self.dyn.step(self.x, self.u_blind)
        self.x = x_next
        self.P = make_spd(F @ self.P @ F.T + self.Q)

    def update(
        self,
        z: npt.ArrayLike,
        rows: npt.ArrayLike,
        R: npt.ArrayLike | None = None,
    ) -> tuple[Array, float]:
        """Correct with channels ``rows`` of ``z`` (the FULL observation).

        -> ``(innovation, NIS)``.

        ``solve``, not ``inv``: S becomes badly conditioned as the arm stretches.
        Joseph, not ``(I-KH)P``: it survives round-off the short form does not.

        ``R`` is the measurement's own (k, k) noise; without it the block
        ``self.R[rows, rows]`` is used. Today both give the same number, since
        the sensor's ``R`` is built as that same block; they diverge once
        ``SerialIMUSensor.calibrate()`` runs on the arm.
        """
        rows_i = np.asarray(rows, dtype=np.intp)
        z_arr = np.asarray(z, dtype=np.float64)
        z_pred, H_full = self.dyn.observe(self.x, self.u_blind)
        H = H_full[rows_i]
        y = z_arr[rows_i] - z_pred[rows_i]
        R_k = self.R[np.ix_(rows_i, rows_i)] if R is None else np.asarray(R, dtype=np.float64)
        if R_k.shape != (rows_i.size, rows_i.size):
            raise ValueError(
                f"R must be ({rows_i.size}, {rows_i.size}) for these rows, "
                f"got {R_k.shape}"
            )
        if self.huber is not None:
            R_k = self._robustify(y, H, R_k, self.huber)
        return y, self._correct(y, H, R_k)

    def _robustify(self, y: Array, H: Array, R_k: Array, k: float) -> Array:
        """``R_k`` with the channels beyond ``huber`` sigma inflated (Huber).

        Each channel is measured against the diagonal of S, not R alone: a
        channel the filter already knows is uncertain (the gyro of a moving link
        with a poorly known velocity) is not an outlier for having a large
        innovation. After inflation, ``S_ii`` equals ``(y_i / k)^2``.
        """
        if not k > 0.0:
            raise ValueError(f"huber must be > 0 or None, got {k}")
        S_diag = np.einsum("ij,jk,ik->i", H, self.P, H) + np.diag(R_k)
        outside = np.abs(y) > k * np.sqrt(S_diag)
        if not outside.any():
            return R_k
        R_k = R_k.copy()
        i = np.flatnonzero(outside)
        R_k[i, i] += (y[i] / k) ** 2 - S_diag[i]
        self.n_robust += int(i.size)
        return R_k

    def _correct(self, y: Array, H: Array, R_k: Array) -> float:
        """The correction itself, with the innovation ``y`` (k,) already formed. -> NIS.

        Split out of ``update`` so other measurements (``EKFFSR``'s contact)
        reuse the SAME arithmetic (Joseph, ``solve``, ``make_spd``) instead of a
        copy that later drifts. The golden check pins it at rtol=1e-12.
        """
        S = make_spd(H @ self.P @ H.T + R_k)
        K = np.linalg.solve(S, H @ self.P).T  # = P H^T S^-1
        self.x = self.x + K @ y
        I_KH = np.eye(self.x.size) - K @ H
        self.P = make_spd(I_KH @ self.P @ I_KH.T + K @ R_k @ K.T)
        return float(y @ np.linalg.solve(S, y))
