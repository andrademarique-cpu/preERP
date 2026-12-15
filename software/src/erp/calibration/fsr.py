"""The FSR inside the silicone dome: penetration -> force reading -> mV -> ohm.

MuJoCo's ``<touch>`` on the dome gives the *contact force*, and on
``Silicone_fsr.xml`` that force was fitted to the bench's **load cells**. It is
not what the FSR outputs. On the bench the FSR402 reads its rest floor for the
first part of a press, leaves it late, rises, and flattens near 1.5 V. This
module is that transfer, fitted to the bench, so a simulated press can produce
the signal the Teensy sends (``FSR.v_mv``).

**Import direction.** numpy and :mod:`erp.core.types` only, like the rest of
``calibration/``: no mujoco, no hardware. The caller measures the penetration
(from MuJoCo, or from a stage) and hands it in.

Two coordinates, and why the model takes one and works in the other
-------------------------------------------------------------------
* **p, geometric penetration** (m): how far the dome has sunk into the solid,
  0 at geometric contact (MuJoCo's ``contact.dist == 0``). On
  ``Silicone_fsr.xml`` this is ``R_esfera - z_centro``, and it is *the same
  number* as the bench's stage travel ``z``, because the sphere model was fitted
  with its contact at ``z = 0``. Every public method takes p.
* **delta, indentation past h1** (m): ``p - contact_origin_m``. h1 is where the
  load cell first passed 0.1 N; its mean over the 50 bench cycles is 0.519 mm.
  The dead zone (0.553 mm, the mean of ``h2 - h1``) and the jump (2.3 N, the
  mean force at h2) were both measured from h1, so they are applied in delta.
  The shift is internal on purpose: a caller cannot forget it or apply it twice.

  The rejected alternative, delta = p, fires ~0.52 mm (one h1) before the bench
  FSR did. ``test_fsr_model.py`` keeps it as the falsification.

The chain
---------
1. delta < ``dead_zone_m`` -> 0 N, 0 mV above rest, ``R`` at its rest value.
   This covers "no contact" (p <= 0) and "contact, but not yet past h1".
2. delta >= ``dead_zone_m`` -> the force reading **jumps** to ``jump_force_n``
   and follows ``jump_force_n + gain_n * ((delta - dead_zone_m) / 1 mm) **
   exponent``. The jump is a modelling decision (2026-12-09), not something the
   bench shows: the bench V leaves rest smoothly.
3. force -> mV through a measured table (``np.interp``; its clamp at the last
   entry *is* the saturation).
4. mV -> ohm through the bench divider: FSR from ``v_supply_mv`` to the pin,
   ``r_fixed_ohm`` from the pin to ground. The bench CSV's ``R_ohm`` column is
   exactly this relation (max relative error 4.2e-6 over 19 538 rows), so R
   carries no information that V does not.

What it does not model
----------------------
* **Hysteresis.** One branch, fitted on loading. Unloading error is reported by
  ``scripts/ajustar_fsr.py``, not fitted.
* **Rate.** The model reads p and nothing else: no velocity, no time. The bench's
  load cells lag (~0.13 s, see ``docs/fsr_model.md``) and their loading samples
  flatten near the top because of it; that is in the fitted curve.
* **Wear.** The force at h2 drifts from 2.98 N (first 10 cycles) to 2.60 N (last
  10). The constants are means over all of them.
* **The arm.** ``fsr_tip`` with the ``herramienta`` contact sinks at most ~0.44
  mm at 24-32 N, which is short of h1 alone, so on the arm as configured this
  model reads 0 always.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from erp.core.types import Array

__all__ = ["FSR402_SILICONE", "FSRModel", "fit_fsr_model"]

_MM = 1e-3  # m per mm


def _frozen(a: npt.ArrayLike) -> Array:
    out = np.array(a, dtype=np.float64)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class FSRModel:
    """FSR402 under the silicone dome, as a function of geometric penetration.

    Attributes:
        contact_origin_m: h1, the bench's contact point, in geometric
            penetration (m). delta = p - this.
        dead_zone_m: indentation past h1 below which the output is rest (m).
        jump_force_n: force reading the FSR jumps to when it fires (N).
        gain_n: force gained per ``mm ** exponent`` past the dead zone (N).
        exponent: shape of the rise past the dead zone (dimensionless).
        force_table_n: forces of the V(F) table, strictly increasing (N).
        mv_table: divider voltage above rest at those forces (mV), monotone
            non-decreasing.
        v_rest_mv: absolute divider voltage at rest (mV). 142.0 on the bench,
            in every rest sample: it is the logger's floor, not a measurement
            of the unloaded FSR.
        v_supply_mv: divider supply (mV).
        r_fixed_ohm: the divider's fixed resistor, pin to ground (ohm).
    """

    contact_origin_m: float
    dead_zone_m: float
    jump_force_n: float
    gain_n: float
    exponent: float
    force_table_n: Array = field(repr=False)
    mv_table: Array = field(repr=False)
    v_rest_mv: float = 142.0
    v_supply_mv: float = 3300.0
    r_fixed_ohm: float = 10_000.0

    def __post_init__(self) -> None:
        f = _frozen(self.force_table_n)
        v = _frozen(self.mv_table)
        if f.ndim != 1 or f.shape != v.shape or f.size < 2:
            raise ValueError("force_table_n and mv_table must be 1-D, equal length, >= 2")
        if np.any(np.diff(f) <= 0.0):
            raise ValueError("force_table_n must be strictly increasing")
        if np.any(np.diff(v) < 0.0):
            raise ValueError("mv_table must be non-decreasing")
        if self.dead_zone_m < 0.0 or self.exponent <= 0.0:
            raise ValueError("dead_zone_m must be >= 0 and exponent > 0")
        object.__setattr__(self, "force_table_n", f)
        object.__setattr__(self, "mv_table", v)

    @property
    def threshold_m(self) -> float:
        """Geometric penetration at which the FSR fires (m): h1 + dead zone."""
        return self.contact_origin_m + self.dead_zone_m

    def indentation(self, penetration_m: npt.ArrayLike) -> Array:
        """Indentation past h1 (m) from geometric penetration (m)."""
        return np.asarray(penetration_m, dtype=np.float64) - self.contact_origin_m

    def _active(self, penetration_m: npt.ArrayLike) -> tuple[Array, npt.NDArray[np.bool_]]:
        delta = self.indentation(penetration_m)
        return delta, delta >= self.dead_zone_m

    def force(self, penetration_m: npt.ArrayLike) -> Array:
        """The FSR's reading expressed as force (N); 0 in the dead zone.

        This is *not* the contact force: at the threshold MuJoCo's touch on
        ``Silicone_fsr.xml`` reads ~1.7 N while this jumps to ``jump_force_n``.
        """
        delta, on = self._active(penetration_m)
        past = np.where(on, delta - self.dead_zone_m, 0.0) / _MM
        return np.where(on, self.jump_force_n + self.gain_n * past**self.exponent, 0.0)

    def millivolts(self, penetration_m: npt.ArrayLike) -> Array:
        """Divider voltage above rest (mV); exactly 0 in the dead zone."""
        _, on = self._active(penetration_m)
        mv = np.interp(self.force(penetration_m), self.force_table_n, self.mv_table)
        return np.where(on, mv, 0.0)

    def resistance_ohm(self, penetration_m: npt.ArrayLike) -> Array:
        """FSR resistance (ohm) through the divider; ~222 kohm at rest."""
        v = self.v_rest_mv + self.millivolts(penetration_m)
        return self.r_fixed_ohm * (self.v_supply_mv - v) / v


def fit_fsr_model(
    indentation_m: npt.ArrayLike,
    force_n: npt.ArrayLike,
    mv_rel: npt.ArrayLike,
    *,
    contact_origin_m: float,
    dead_zone_m: float,
    jump_force_n: float,
    exponents: npt.ArrayLike | None = None,
    bin_n: float = 0.5,
    min_per_bin: int = 20,
) -> FSRModel:
    """Fit gain, exponent and the V(F) table from bench loading samples.

    Args:
        indentation_m: delta of each sample, **already relative to h1** (m) --
            on the bench, ``z - h1`` with that cycle's own h1.
        force_n: load-cell force, base removed (N).
        mv_rel: divider voltage above rest (mV).
        contact_origin_m, dead_zone_m, jump_force_n: chosen, not fitted; they
            are stored as given.
        exponents: grid searched for ``exponent``. For each one ``gain_n`` has a
            closed form (least squares with the intercept pinned at
            ``jump_force_n``), so the search is exact on the grid and
            deterministic -- refitting the same samples reproduces the model
            bit for bit, which is what the bench test asserts.
        bin_n: width of the force bins of the V(F) table (N).
        min_per_bin: bins with fewer samples are dropped.

    Only samples with delta >= ``dead_zone_m`` are used, for both fits: the
    dead zone is the model's, not the data's, so samples inside it say nothing
    about either curve.
    """
    d = np.asarray(indentation_m, dtype=np.float64)
    f = np.asarray(force_n, dtype=np.float64)
    v = np.asarray(mv_rel, dtype=np.float64)
    if not (d.shape == f.shape == v.shape) or d.ndim != 1:
        raise ValueError("indentation_m, force_n and mv_rel must be 1-D and equal length")
    on = (d >= dead_zone_m) & np.isfinite(f) & np.isfinite(v)
    if np.count_nonzero(on) < 2 * min_per_bin:
        raise ValueError("too few samples past the dead zone to fit")
    x = (d[on] - dead_zone_m) / _MM
    y = f[on] - jump_force_n

    # 0.50, 0.51, ... 2.00 as k / 100, so each value is the correctly rounded
    # decimal rather than an accumulated 0.9500000000000004.
    grid = np.arange(50, 201) / 100.0 if exponents is None else np.asarray(exponents, float)
    best: tuple[float, float, float] | None = None
    for n in grid:
        xn = x**n
        den = float(xn @ xn)
        if den == 0.0:
            continue
        k = float(xn @ y) / den
        sse = float(np.sum((k * xn - y) ** 2))
        if best is None or sse < best[0]:
            best = (sse, float(n), k)
    if best is None:
        raise ValueError("no exponent in the grid gave a fit")
    _, exponent, gain = best

    fb, vb = f[on], v[on]
    edges = np.arange(np.floor(fb.min() / bin_n) * bin_n, fb.max() + bin_n, bin_n)
    idx = np.digitize(fb, edges)
    centres, mvs = [], []
    for i in np.unique(idx):
        m = idx == i
        if np.count_nonzero(m) >= min_per_bin:
            centres.append(float(np.median(fb[m])))
            mvs.append(float(np.median(vb[m])))
    if len(centres) < 2:
        raise ValueError("fewer than two populated force bins for the V(F) table")
    table_f = np.array(centres)
    table_v = np.maximum.accumulate(np.array(mvs))

    return FSRModel(
        contact_origin_m=contact_origin_m,
        dead_zone_m=dead_zone_m,
        jump_force_n=jump_force_n,
        gain_n=gain,
        exponent=exponent,
        force_table_n=table_f,
        mv_table=table_v,
    )


#: Fitted 2026-12-09 by ``python scripts/ajustar_fsr.py`` on the loading branch
#: (fase 1) of the ODD cycles of
#: ``electronics/FSR/ensayo-fsr-20261109-1931_celda1kg.csv``, with
#: delta = z - h1 per cycle from ``h1-h2-celda1kg.csv``. ``contact_origin_m``,
#: ``dead_zone_m`` and ``jump_force_n`` are chosen, not fitted: the 50-cycle
#: means of h1, h2 - h1 and the force at h2. Scored on the EVEN cycles replayed
#: through ``Silicone_fsr.xml``: loading rms 49.8 mV, onset at h2 + 0.012 +-
#: 0.041 mm (worst 0.100). Refitting the same file must reproduce every digit;
#: ``test_fsr_model.py`` checks that.
FSR402_SILICONE = FSRModel(
    contact_origin_m=0.000519,
    dead_zone_m=0.000553,
    jump_force_n=2.3,
    gain_n=4.754753445388918,
    exponent=0.95,
    force_table_n=np.array((
        1.8280500000000002, 2.2535749999999997, 2.7599, 3.2711, 3.7450249999999996,
        4.257675, 4.75415, 5.25455, 5.7517249999999995, 6.260125,
        6.76225, 7.216900000000001, 7.69185, 8.1662, 8.70695,
    )),
    mv_table=np.array((
        127.9, 176.0, 279.0, 332.5, 419.9,
        496.2, 634.9, 851.8, 968.9, 1097.5,
        1221.7, 1282.7, 1307.2, 1307.2, 1312.7,
    )),
)
