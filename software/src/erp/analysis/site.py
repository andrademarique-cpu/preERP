"""From filter state to a site's position, with its full covariance.

Touches mujoco only through ``erp.sim.mujoco``, never the API directly.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from erp.core.types import Array, IntArray
from erp.sim.mujoco import H_dyn, h_dyn

__all__ = ["propagate_to_site"]


def propagate_to_site(
    XH: Array,
    PP: Array,
    model: Any,
    data: Any,
    rows: IntArray,
) -> tuple[Array, Array]:
    """Position of a ``framepos`` sensor and its covariance, propagated from the state.

    p = h(x)[rows],   Sigma_p = H P H^T   with   H = dh/dx [rows]   (3 x nx)

    FULL covariance, not sqrt(diag(P)) per joint: the effector depends on all
    three joints at once, and the filter's correlations between them change
    the band. Over the golden run the error ellipsoid's major axis sits a median
    24.9 degrees (max 45.0) off the nearest world axis, so per-axis sigmas
    understate the worst direction by a median 9.6% and up to 39.7%. For the
    per-axis band use ``np.sqrt(np.einsum("nii->ni", C))``; an ellipse needs C.

    -> p (N, 3) m, world frame;  C (N, 3, 3) m^2
    """
    u = np.zeros(model.nu)
    p = np.empty((len(XH), 3))
    C = np.empty((len(XH), 3, 3))
    for i, (x, P) in enumerate(zip(XH, PP, strict=True)):
        p[i] = h_dyn(x, u, model, data)[rows]
        H = H_dyn(x, u, model, data)[rows]
        C[i] = H @ P @ H.T
    return p, C
