"""The rotation between an IMU as mounted and the model's sensor site.

**Import direction.** numpy only; nothing in ``erp``. Same rule as
:mod:`erp.calibration.rest`: ``sensors/`` may import this, never the reverse.

Why a rotation and not a bias
-----------------------------
:func:`~erp.calibration.rest.rest_bias` removes "bias + mounting at this pose"
as one additive vector. A mounting tilt is a *rotation*. Once the link turns,
the additive correction stops cancelling it, and the residual grows with the
pose. Measured on the MyPalletizer260 (session ``20261215-184753``, 2026-12-15):

- IMU_0's home "bias" of 0.73 m/s² on its tangential axis is a 4.4° tilt.
  After the additive correction the static residual was 0.15 m/s² at J2 = 15°
  and 0.87 m/s² at J2 = 61°.
- IMU_1 is turned 5.9°, mostly about its gravity-at-home axis. A rest window
  cannot see that rotation at all: gravity lies along the axis. A planar model
  can only read the resulting lateral component as base rotation, so the
  filter's J1 drifted 2° to 5° over the session.
- Rotations fitted here on poses with J2 ≤ 15° and J3 ≈ 0 brought the J2 = 61°
  residuals to ≤ 0.15 m/s². Applied unchanged to two earlier sessions of the
  same day with J3 ±35°, neither in the fit, they took the joint error from
  3.4-4.6° RMS to 0.6-1.05° (with the gravity-only accelerometer of
  :func:`erp.sim.mujoco.observe_gravedad_with_jacobian`).

The fit
-------
Wahba's problem: given pairs of the same physical vector seen in the sensor
frame (``measured``) and predicted in the site frame (``expected``), find the
proper rotation ``R`` minimising ``sum |R m_i - e_i|^2``. The SVD solution
(Markley 1988), with the determinant forced to +1 so a reflection is never
returned.

At rest the vector is gravity, so the pairs come from static poses. **One pose
fixes only two of the three angles.** The rotation about gravity itself is
invisible, which is exactly IMU_1's case at home. The fit therefore refuses
when the expected vectors do not span two directions. In practice that means
the link must have been held still at two pitches that differ by a few degrees.

Additive offsets are not fitted. A true accelerometer offset and a small tilt
look alike at one pose and separate only with large pitch changes. The caller
removes whatever the rotation leaves at rest with the usual rest bias.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = ["MountingFit", "mounting_rotation"]

MIN_SPREAD_RAD = np.deg2rad(2.0)
"""Smallest angle the expected vectors must span: below it the rotation about
their common direction is not determined (refused, not guessed)."""


@dataclass(frozen=True)
class MountingFit:
    """The fitted rotation and how well it explains its own data.

    ``R`` maps a vector from the sensor frame (as decoded, axis map applied) to
    the model's site frame: ``v_site = R @ v_sensor``. It applies to the
    accelerometer and the gyroscope of the same chip alike.
    """

    R: npt.NDArray[np.float64]
    angle_deg: float
    axis: npt.NDArray[np.float64]
    residuals: npt.NDArray[np.float64]
    """(n,) ``|R m_i - e_i|`` per pair, in the units of the input (m/s²)."""
    spread_deg: float
    """Largest angle between any two expected vectors."""


def mounting_rotation(
    measured: npt.ArrayLike,
    expected: npt.ArrayLike,
    *,
    min_spread_rad: float = MIN_SPREAD_RAD,
) -> MountingFit:
    """Fit ``R`` with ``R @ measured[i] ~ expected[i]``. -> :class:`MountingFit`.

    Parameters
    ----------
    measured:
        (n, 3), the vector in the sensor frame. For an accelerometer at rest,
        the mean reading over a still window *before* any additive bias is
        removed, m/s².
    expected:
        (n, 3), the same vector predicted in the site frame by the model at the
        pose read back from the arm, m/s². Gravity only: a prediction that
        includes the servo's instantaneous acceleration is not a rest reading.
    min_spread_rad:
        Refuse unless two of the ``expected`` vectors are at least this far
        apart.

    Raises
    ------
    ValueError
        Shapes disagree, fewer than two pairs, or the expected vectors do not
        span two directions.
    """
    m = np.asarray(measured, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] != 3 or m.shape != e.shape:
        raise ValueError(f"measured and expected must both be (n, 3); got {m.shape}, {e.shape}")
    if m.shape[0] < 2:
        raise ValueError(f"need at least 2 pairs, got {m.shape[0]}")
    u = e / np.linalg.norm(e, axis=1, keepdims=True)
    cosines = np.clip(u @ u.T, -1.0, 1.0)
    spread = float(np.arccos(cosines.min()))
    if spread < min_spread_rad:
        raise ValueError(
            f"the expected vectors span {np.rad2deg(spread):.2f} deg, below "
            f"{np.rad2deg(min_spread_rad):.2f}: the rotation about their common "
            "direction is not determined. Hold the link still at a second pitch."
        )
    B = e.T @ m
    U, _, Vt = np.linalg.svd(B)
    D = np.diag([1.0, 1.0, float(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    angle = float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(w))
    axis = w / n if n > 0.0 else np.zeros(3)
    res = np.linalg.norm(m @ R.T - e, axis=1)
    return MountingFit(
        R=R, angle_deg=float(np.rad2deg(angle)), axis=axis, residuals=res,
        spread_deg=float(np.rad2deg(spread)),
    )
