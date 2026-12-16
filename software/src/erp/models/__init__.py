"""Model contracts and linear dynamics. Numpy only: no hardware, no mujoco.

The MuJoCo implementation of ``DiscreteDynamics`` lives in ``erp.sim.dynamics``;
keeping it out of here is what lets the EKF be tested without mujoco loaded.
"""

from erp.models.base import ContactGeometry, DiscreteDynamics
from erp.models.linear import LinearDynamics, affine_predict

__all__ = ["ContactGeometry", "DiscreteDynamics", "LinearDynamics", "affine_predict"]
