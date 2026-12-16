"""Blind EKF + the fingertip FSR as an ON/OFF contact. Joseph form, like ``EKF``.

Contact enters as a MEASUREMENT of the signed distance from the dome to the
nearest known solid, d(x) (negative inside), with its Jacobian D from a
``ContactGeometry``. The dynamics stay contact-free on purpose: with a solid
floor inside the blind model the estimate stuck to the floor on lift-off
(5.97 mm inside at 69.5 sigma, J1 off by 6.6 degrees for good).

- ON  -> equality: "the dome is on the surface", z = -pen_on, h(x) = d(x).
         ``pen_on`` is how far the contact really sinks: 0 on a rigid bench,
         ~0.4 mm in simulation with the ``tool`` contact class
         (``mechanical/mujoco_assets/contact.xml``).
- OFF -> INEQUALITY d(x) >= 0, applied only when the estimate is INSIDE
         (d < -tol_off), as a pseudo-measurement z = 0 that pushes it out. When
         outside nothing is touched, neither x nor P: OFF does not say where the
         tool is, only that it is not pressing (a light touch below threshold
         also reads OFF). Treating it as an equality would pull a free estimate
         onto the surface; ``test_ekf_fsr.py`` carries the falsification.

The FSR reading arrives as one more row of the ``Measurement``: the model's
``<touch name="fsr_force">``, in NEWTONS, in the same serial line and with the
same timestamp as the IMUs. With ``fsr_row`` set, ``update`` splits it off: the
other rows go to ``EKF.update`` and the FSR row to
``update_contact(F > threshold_n)``. So contact passes through ``FilterRunner``
like any measurement, with no change to the runner or to ``Measurement``.

That row must NEVER reach ``EKF.update`` as an ordinary channel: the blind
model has no contact, its ``<touch>`` always reads 0, and the whole force would
become innovation of an ``h`` that cannot explain it.

BLIND, like ``EKF``: ``update_contact`` takes a bool and nothing else. No ``u``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from erp.core.types import Array
from erp.estimators.ekf import EKF
from erp.models.base import ContactGeometry, DiscreteDynamics

__all__ = ["EKFFSR", "Contact"]


class Contact(NamedTuple):
    """One FSR reading as the filter used it, for plots and metrics.

    ``step`` is the number of predicts done when it was applied, so its instant
    is ``t0 + step * dt`` of the ``FilterRunner`` (the runner advances to the
    sample's step BEFORE correcting).
    """

    step: int
    force_n: float            # what the FSR read, N
    in_contact: bool          # force_n > threshold_n
    d_before: float           # d(x) of the estimate BEFORE correcting, m (negative inside)
    innovation: float | None  # m; None if there was no correction (OFF, estimate outside)
    nis: float | None


class EKFFSR(EKF):
    """``EKF`` + ``update_contact(in_contact)``.

    Parameters
    ----------
    x0, P0, Q, R, dyn:
        As in ``EKF``. ``dyn`` must be contact-free (see the module docstring).
    geometry:
        ``ContactGeometry`` of the scene map, with the same ``nx`` as ``dyn``.
    sig_contact:
        Std of the contact pseudo-measurement, m. Small (1 mm default): when the
        FSR says it touches, the dome is on the surface to the precision of the
        map geometry, not of an IMU.
    pen_on:
        Expected penetration with the FSR ON, m (>= 0).
    tol_off:
        How far inside the estimate may be with the FSR OFF before it is
        corrected, m (>= 0).
    fsr_row:
        Index of the FSR row in ``sensordata`` (``rows_of(model, "fsr_force")``).
        With ``None``, ``update`` is exactly ``EKF``'s.
    threshold_n:
        Force counted as ON, N. 1 N default: in the plant the FSR reads 0 N
        16 mm above the floor and 24-32 N resting on it
        (``scripts/measure_penetration.py``). The real sensor needs its own value.
    """

    def __init__(
        self,
        x0: npt.ArrayLike,
        P0: npt.ArrayLike,
        Q: npt.ArrayLike,
        R: npt.ArrayLike,
        dyn: DiscreteDynamics,
        geometry: ContactGeometry,
        *,
        sig_contact: float = 1e-3,
        pen_on: float = 0.0,
        tol_off: float = 0.0,
        fsr_row: int | None = None,
        threshold_n: float = 1.0,
    ) -> None:
        super().__init__(x0, P0, Q, R, dyn)
        if geometry.nx != dyn.nx:
            raise ValueError(f"the geometry has nx={geometry.nx}, the dynamics {dyn.nx}")
        if sig_contact <= 0.0:
            raise ValueError(f"sig_contact must be > 0, got {sig_contact}")
        if pen_on < 0.0 or tol_off < 0.0:
            raise ValueError(f"pen_on and tol_off must be >= 0: {pen_on}, {tol_off}")
        self.geometry = geometry
        self.R_contact: Array = np.array([[float(sig_contact) ** 2]])
        self.pen_on = float(pen_on)
        self.tol_off = float(tol_off)
        if fsr_row is not None and fsr_row < 0:
            raise ValueError(f"fsr_row must be >= 0, got {fsr_row}")
        self.fsr_row = None if fsr_row is None else int(fsr_row)
        self.threshold_n = float(threshold_n)
        self.steps = 0
        self.contacts: list[Contact] = []
        """Every FSR reading that went through ``update``, in order. Grows without
        bound: a live consumer drains it with ``take_contacts``."""

    def predict(self) -> None:
        """``EKF.predict``, counting steps to stamp each ``Contact``."""
        super().predict()
        self.steps += 1

    def update(
        self,
        z: npt.ArrayLike,
        rows: npt.ArrayLike,
        R: npt.ArrayLike | None = None,
    ) -> tuple[Array, float]:
        """``EKF.update``, with the FSR row diverted to ``update_contact``.

        The other rows (IMUs) first, then the contact, so the contact is
        linearised at the already-corrected estimate. -> ``(innovation, NIS)`` of
        the IMUs, so the runner's ``History`` does not mix a contact NIS with the
        12-channel one. If the measurement carries ONLY the FSR, returns the
        contact's (or ``(empty, nan)`` if there was no correction).
        """
        rows_i = np.asarray(rows, dtype=np.intp)
        if self.fsr_row is None or self.fsr_row not in rows_i:
            return super().update(z, rows_i, R)
        z_arr = np.asarray(z, dtype=np.float64)
        rest = rows_i != self.fsr_row
        y: Array = np.zeros(0)
        nis = float("nan")
        if rest.any():
            R_k = None if R is None else np.asarray(R, dtype=np.float64)[np.ix_(rest, rest)]
            y, nis = super().update(z_arr, rows_i[rest], R_k)
        force = float(z_arr[self.fsr_row])
        on = force > self.threshold_n
        d, res = self._contact(on)
        self.contacts.append(Contact(
            self.steps, force, on, d,
            None if res is None else res[0], None if res is None else res[1],
        ))
        if not rest.any() and res is not None:
            return np.array([res[0]]), res[1]
        return y, nis

    def take_contacts(self) -> list[Contact]:
        """Return the accumulated ``Contact`` records and empty the list."""
        out, self.contacts = self.contacts, []
        return out

    def update_contact(self, in_contact: bool) -> tuple[float, float] | None:
        """Correct with a binary FSR reading. -> ``(innovation m, NIS)`` or None.

        None means no correction was applied (OFF with the estimate outside), and
        then ``x`` and ``P`` are bit-identical.
        """
        return self._contact(in_contact)[1]

    def _contact(self, in_contact: bool) -> tuple[float, tuple[float, float] | None]:
        """``update_contact``, also returning ``d(x)`` BEFORE the correction, m."""
        d, D = self.geometry.distance(self.x)
        if in_contact:
            z = -self.pen_on
        elif d < -self.tol_off:
            z = 0.0
        else:
            return float(d), None
        y = np.array([z - d])
        nis = self._correct(y, np.asarray(D, dtype=np.float64)[None, :], self.R_contact)
        return float(d), (float(y[0]), nis)
