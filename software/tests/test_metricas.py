"""``erp.analysis.metricas``: the estimate against a reference read from the arm.

Pure numpy over synthetic series, so no mujoco marker. Every metric is paired
with the broken variant it exists to reject, in the shape of ``test_clock.py``:
the correct version passes a bound and the broken one is asserted to miss it,
and the assertion says by how much, so a mild failure is not overstated.
"""

from __future__ import annotations

import numpy as np
import pytest

from erp.analysis.lag import estimate_lag
from erp.analysis.metricas import (
    confusion_contacto,
    episodios,
    error_juntas,
    interpolar,
    latencias_inicio,
    mejor_desfase,
    nees_juntas,
    nis_por_ventana,
)

# A dense estimate (60 Hz) and a sparse reference (12.5 Hz), like the bench.
T_EST = np.arange(0.0, 10.0, 1.0 / 60.0)
T_REF = np.arange(0.5, 9.5, 0.08)


def _motion(t: np.ndarray) -> np.ndarray:
    """(n, 3) rad: three joints moving at different rates, none of them linear."""
    return np.column_stack([0.5 * np.sin(1.3 * t), 0.3 * np.sin(0.7 * t + 1.0),
                            0.2 * np.cos(2.1 * t)])


def test_interpolar_is_nan_outside_the_source_span() -> None:
    v = interpolar([-1.0, 0.5, 2.0], [0.0, 1.0], [[0.0, 10.0], [1.0, 20.0]])
    assert np.isnan(v[0]).all() and np.isnan(v[2]).all()
    np.testing.assert_allclose(v[1], [0.5, 15.0])
    # Broken variant: bare np.interp holds the end value, so a sample before
    # the estimate existed compares as if it did.
    assert np.interp(-1.0, [0.0, 1.0], [0.0, 1.0]) == 0.0


def test_error_is_zero_for_a_perfect_estimate_with_a_late_reference() -> None:
    lag = 0.12
    q_ref = _motion(T_REF - lag)            # the readback describes t - lag
    e = error_juntas(T_REF, q_ref, T_EST, _motion(T_EST), desfase=lag)
    assert e.rms_total < 2e-4               # linear interpolation of a 60 Hz curve
    # Broken variant: ignoring the reference's lag charges it to the filter --
    # here 33x the interpolation floor, on an estimate that is exact.
    e0 = error_juntas(T_REF, q_ref, T_EST, _motion(T_EST), desfase=0.0)
    assert e0.rms_total > 30 * e.rms_total


def test_error_interpolates_the_estimate_not_the_reference() -> None:
    q_ref = _motion(T_REF)
    e = error_juntas(T_REF, q_ref, T_EST, _motion(T_EST))
    assert e.err.shape[0] == T_REF.size
    # Broken variant: interpolating the 12.5 Hz reference onto the 60 Hz
    # estimate invents points of a sparse series, and the "error" it reports
    # on an exact estimate is the reference's own interpolation error.
    broken = interpolar(T_EST, T_REF, q_ref)
    ok = np.isfinite(broken).all(axis=1)
    rms_broken = float(np.sqrt(np.mean((_motion(T_EST)[ok] - broken[ok]) ** 2)))
    assert rms_broken > 10 * e.rms_total


def test_mejor_desfase_recovers_the_readback_lag() -> None:
    lag = 0.1
    q_ref = _motion(T_REF - lag)
    found = mejor_desfase(T_REF, q_ref, T_EST, _motion(T_EST), max_s=0.5, n=201)
    assert found == pytest.approx(lag, abs=0.0026)   # 2.5 ms grid


def test_mejor_desfase_finds_an_estimate_that_lags_the_readback() -> None:
    # The case the bench met on the arm (2026-12-14): the readback is on time
    # and the ESTIMATE describes t - lag. The answer is negative.
    lag = 0.25
    q_est = _motion(T_EST - lag)
    found = mejor_desfase(T_REF, _motion(T_REF), T_EST, q_est, max_s=0.5, n=201)
    assert found == pytest.approx(-lag, abs=0.0026)
    e = error_juntas(T_REF, _motion(T_REF), T_EST, q_est, desfase=found)
    assert e.rms_total < 2e-3
    # Broken variant: the old one-sided sweep (lag >= 0 only) pins at 0, and
    # leaves the whole lag in the error, where it reads as a filter bias.
    one_sided = estimate_lag(T_EST, q_est, T_REF, _motion(T_REF), max_lag_s=0.5, n=201)
    assert one_sided == pytest.approx(0.0, abs=1e-12)
    rms_broken = error_juntas(T_REF, _motion(T_REF), T_EST, q_est, desfase=one_sided).rms_total
    assert rms_broken > 20 * e.rms_total


def test_nees_uses_the_full_block() -> None:
    rng = np.random.default_rng(0)
    k, n = 3, 20000
    A = np.array([[1.0, 0.0, 0.0], [0.95, 0.3, 0.0], [0.5, 0.2, 0.1]]) * 1e-2
    P = A @ A.T                              # strongly correlated joints
    err = rng.multivariate_normal(np.zeros(k), P, size=n)
    nees, cob = nees_juntas(err, np.broadcast_to(P, (n, k, k)))
    assert np.mean(nees) == pytest.approx(3.0, rel=0.03)
    assert np.all(np.abs(cob - 0.954) < 0.01)
    # Broken variant: the diagonal alone. Its MEAN is still k -- E[sum e_i^2 /
    # P_ii] = k whatever the correlation -- so a mean check cannot catch it.
    # What it loses is direction: a 5-sigma error along the ellipse's thin
    # axis, which the filter claims is near impossible, reads as NEES 0.41
    # with every joint inside 0.6 sigma.
    w, V = np.linalg.eigh(P)
    e = 5.0 * np.sqrt(w[0]) * V[:, 0]
    full, _ = nees_juntas(e[None, :], P[None, :, :])
    assert full[0] == pytest.approx(25.0)
    Pd = np.diag(np.diag(P))
    diag, cob_diag = nees_juntas(e[None, :], Pd[None, :, :])
    assert diag[0] < 0.5 and np.all(cob_diag == 1.0)


def test_episodios_end_at_the_first_sample_after() -> None:
    t = np.arange(10) * 0.1
    a = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0, 1], dtype=bool)
    ep = episodios(t, a)
    assert ep == [(pytest.approx(0.1), pytest.approx(0.3)),
                  (pytest.approx(0.5), pytest.approx(0.8)),
                  (pytest.approx(0.9), pytest.approx(0.9))]
    # Broken variant: ending at the last True sample makes a 2-sample touch
    # last one sample period instead of two.
    assert ep[0][1] - ep[0][0] == pytest.approx(0.2)


def test_latencias_pair_each_onset_with_the_nearest_reference() -> None:
    on = np.array([1.05, 3.0, 7.0])
    ref = np.array([1.0, 2.98, 5.0])
    lat = latencias_inicio(on, ref, ventana=0.5)
    np.testing.assert_allclose(lat[:2], [0.05, 0.02])
    assert np.isnan(lat[2])                  # nothing within 0.5 s of 7.0
    # Broken variant: pairing by index would give 7.0 - 5.0 = 2 s, a "latency"
    # longer than any touch, for an onset that has no reference at all.
    assert on[2] - ref[2] == pytest.approx(2.0)


def test_confusion_does_not_score_the_boundary() -> None:
    d = np.array([-0.005, -0.005, 0.005, 0.005, 0.001, -0.001, np.nan])
    on = np.array([1, 0, 1, 0, 1, 0, 1], dtype=bool)
    c = confusion_contacto(on, d, banda=0.002)
    assert (c.vp, c.fn, c.fp, c.vn, c.frontera, c.sin_ref) == (1, 1, 1, 1, 2, 1)
    assert c.precision == pytest.approx(0.5) and c.sensibilidad == pytest.approx(0.5)
    # Broken variant: banda = 0 scores the +1 mm ON as a false positive and the
    # -1 mm OFF as a miss -- two errors that are below what the map resolves.
    c0 = confusion_contacto(on, d, banda=0.0)
    assert (c0.fp, c0.fn) == (2, 2)


def test_nis_por_ventana_splits_around_events() -> None:
    t = np.arange(0.0, 10.0, 0.05)
    nis = np.where(np.abs(t - 5.0) <= 0.5, 100.0, 12.0)
    cerca, lejos = nis_por_ventana(t, nis, [5.0], ancho=0.5)
    assert np.all(cerca == 100.0) and np.all(lejos == 12.0)
    # Broken variant: the median of everything hides the contact entirely.
    assert np.median(nis) == 12.0
