"""Discrete-dynamics contract: one transition step and one observation.

The decoupling that matters most: **the EKF must not hold an MjModel**. While
it does, it cannot be run against a closed-form linear model, and without that
the only evidence the filter is right is that its plots look reasonable. Numpy
only: this module must import without mujoco. The MuJoCo implementation lives in
``erp.sim.dynamics``.

Why PAIRS instead of four separate f / F / h / H methods:

1. The value and its Jacobian are guaranteed to come from the SAME
   linearisation point. Separate methods allow evaluating them at different x,
   a bug that does not crash but slowly diverges.
2. On MuJoCo the MjData load is shared. The measured saving is ~8%, not 50%:
   ``mjd_transitionFD`` is the cost, not the load.
"""

from __future__ import annotations

from typing import Protocol

from erp.core.types import Array

__all__ = ["ContactGeometry", "DiscreteDynamics"]


class DiscreteDynamics(Protocol):
    """A fixed-step transition and an observation, each with its Jacobian.

    ``nx`` is the state dimension in the TANGENT space (``2*nv + na`` on MuJoCo:
    ``nv``, not ``nq``), which is what makes a finite-difference Jacobian valid.
    """

    nx: int
    """State dimension."""

    nz: int
    """Dimension of the FULL observation, before selecting rows."""

    nu: int
    """Control dimension. This project's EKF always passes zeros."""

    dt: float
    """Native step, s. Not schedule invariant: see ``make_Q``."""

    def step(self, x: Array, u: Array) -> tuple[Array, Array]:
        """``(x_next, F)``: x_{k+1} and df/dx, both evaluated at ``(x, u)``.

        ``F`` is the Jacobian at the INPUT x, not the output.
        """
        ...

    def observe(self, x: Array, u: Array) -> tuple[Array, Array]:
        """``(z, H)``: full observation ``(nz,)`` and dh/dx ``(nz, nx)`` at ``(x, u)``.

        Returns ALL channels; the caller selects with the ``Measurement``'s ``rows``.
        """
        ...


class ContactGeometry(Protocol):
    """SIGNED distance from the tool to the nearest known solid.

    Turns a binary contact sensor (the FSR: touching / not touching) into
    something an EKF can use: a scalar measurement ``d(x)`` with its Jacobian.
    Contact enters through the MEASUREMENT, not the dynamics, on purpose (see
    ``erp.estimators.ekf_fsr``). Like ``DiscreteDynamics`` the value and its
    Jacobian come as a PAIR from the same point, and nothing here knows about
    mujoco; the real implementation is ``erp.sim.dynamics.MujocoContactGeometry``.
    """

    nx: int
    """State dimension, the same as the filter dynamics'."""

    def distance(self, x: Array) -> tuple[float, Array]:
        """``(d, D)``: distance in m (NEGATIVE inside the solid) and dd/dx ``(nx,)``.

        World frame. ``D`` is zero in the velocity and activation blocks: the
        distance depends only on the pose.
        """
        ...
