"""``MujocoDynamics``: MuJoCo behind the ``DiscreteDynamics`` contract.

This is what keeps the ``MjModel`` out of the EKF: the filter talks to a numpy
protocol, and this module is the only place where that protocol is satisfied
with real physics. It does not call the mujoco API itself; it calls
``erp.sim.mujoco``, so no ``Any`` escapes towards the estimator.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from erp.core.types import Array
from erp.sim.mujoco import (
    observe_gravity_with_jacobian,
    observe_with_jacobian,
    state_dim,
    step_with_jacobian,
)
from erp.sim.plant import distance_with_jacobian, geoms_by_class

MjModel = Any
MjData = Any

__all__ = ["MujocoContactGeometry", "MujocoDynamics"]


class MujocoDynamics:
    """``DiscreteDynamics`` over an ``MjModel`` + ``MjData``.

    The model passed in decides whether a filter using it is sound, and that
    choice is not this module's: ``blind_variant`` turns the activations into a
    random walk (what the blind EKF estimates instead of the command it never
    receives), while the plant model decays them to zero. The plant GENERATES
    the truth; the filter never runs on it.

    Owns its ``MjData``, so it is neither reentrant nor thread-safe. The filter
    runs on the main thread here; a second filter needs a second ``MjData``.

    Parameters
    ----------
    model, data:
        What ``erp.sim.plant.blind_variant`` returns.
    eps:
        Finite-difference step (``mjd_transitionFD``, or the centred one of
        ``observe_gravity_with_jacobian``).
    accelerometer:
        What an accelerometer reads in ``observe``. ``"full"`` (default, the
        golden run): gravity + ``mj_forward``'s instantaneous ``qacc``.
        ``"gravity"``: ``qacc := 0``, gravity and velocity terms only. On the real
        arm the instantaneous ``qacc`` lets the filter explain a 1-sigma residual
        with a phantom acceleration and shifts J2/J3 by ~4 degrees; see
        ``erp.sim.mujoco.observe_gravity_with_jacobian``. ``step`` is unchanged.
    """

    ACCELEROMETERS = ("full", "gravity")

    def __init__(
        self, model: MjModel, data: MjData, *, eps: float = 1e-6, accelerometer: str = "full"
    ) -> None:
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if accelerometer not in self.ACCELEROMETERS:
            raise ValueError(
                f"accelerometer must be one of {self.ACCELEROMETERS}, not {accelerometer!r}"
            )
        self.accelerometer = accelerometer
        self.model = model
        self.data = data
        self.eps = float(eps)
        self.nx: int = state_dim(model)
        self.nz: int = int(model.nsensordata)
        self.nu: int = int(model.nu)
        self.dt: float = float(model.opt.timestep)

    def step(self, x: npt.ArrayLike, u: npt.ArrayLike) -> tuple[Array, Array]:
        """``(x_next, F)``, both from a single ``MjData`` load."""
        x_next, F = step_with_jacobian(
            np.asarray(x, dtype=np.float64),
            np.asarray(u, dtype=np.float64),
            self.model,
            self.data,
            self.eps,
        )
        return np.asarray(x_next, dtype=np.float64), np.asarray(F, dtype=np.float64)

    def observe(self, x: npt.ArrayLike, u: npt.ArrayLike) -> tuple[Array, Array]:
        """Full ``(z, H)`` from the same point. See ``accelerometer``."""
        obs = (observe_gravity_with_jacobian if self.accelerometer == "gravity"
               else observe_with_jacobian)
        z, H = obs(
            np.asarray(x, dtype=np.float64),
            np.asarray(u, dtype=np.float64),
            self.model,
            self.data,
            self.eps,
        )
        return np.asarray(z, dtype=np.float64), np.asarray(H, dtype=np.float64)

    def __repr__(self) -> str:
        return (
            f"MujocoDynamics(nx={self.nx}, nz={self.nz}, nu={self.nu}, "
            f"dt={self.dt * 1e3:.0f} ms, accelerometer={self.accelerometer})"
        )


class MujocoContactGeometry:
    """``ContactGeometry`` over the scene MAP: the tool against known solids.

    The model passed in is the PLANT loaded with ``load_model`` (e.g.
    ``MyPalletizer260_fsr.xml`` or ``MyPalletizer260_fsr_stairs.xml``), NOT the
    blind dynamics model. That split is deliberate: the map needs the solids
    (floor and props with ``conaffinity = 2``) and the filter's dynamics must not
    have them, or the estimate sticks to the floor on lift-off
    (``scripts/measure_penetration.py``). Both share the arm (same nq = nv and
    joint order), so ``x[:nv]`` indexes both.

    ``tool`` is the SENSING geom, by name: ``fsr_tip``, the dome over the
    ``<touch>`` pad. ON means the dome touched, not the adapter cylinder or the
    ``ee_collider``.

    ``nx`` is the FILTER's (blind model, na = 3, nx = 11), not the map's (plant,
    na = 0, nx = 8). Activations do not move the distance, so their block of
    ``D`` is zero. ``data`` is the map's own ``MjData``; its qpos is written on
    every call.
    """

    def __init__(
        self,
        model: MjModel,
        data: MjData,
        nx: int,
        *,
        tool: str = "fsr_tip",
        dist_max: float = 0.5,
    ) -> None:
        names = [str(model.geom(g).name) for g in range(int(model.ngeom))]
        if tool not in names:
            named = sorted(n for n in names if n)
            raise KeyError(f"the map has no geom {tool!r}; it has {named}")
        _, obstacles = geoms_by_class(model)
        if obstacles.size == 0:
            raise ValueError("the map has no solids (no geom with conaffinity = 2)")
        if int(model.nq) != int(model.nv) or nx < 2 * int(model.nv):
            raise ValueError(
                f"the map (nq={model.nq}, nv={model.nv}) does not fit a state of nx={nx}"
            )
        self.model = model
        self.data = data
        self.tool = np.array([names.index(tool)], dtype=np.intp)
        self.obstacles = obstacles
        self.dist_max = float(dist_max)
        self.nx: int = int(nx)

    def distance(self, x: npt.ArrayLike) -> tuple[float, Array]:
        xa = np.asarray(x, dtype=np.float64)
        if xa.size != self.nx:
            raise ValueError(f"x has {xa.size} elements, the map expects {self.nx}")
        return distance_with_jacobian(
            self.model, self.data, xa, self.tool, self.obstacles, self.dist_max
        )

    def __repr__(self) -> str:
        name = self.model.geom(int(self.tool[0])).name
        return (
            f"MujocoContactGeometry(tool={name!r}, "
            f"obstacles={len(self.obstacles)}, nx={self.nx})"
        )
