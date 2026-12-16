"""ADR-0002 P4: `MujocoDynamics` is the f/F/h/H path, paired and unchanged.

The phase's promise is that the EKF stops holding an `MjModel` without any
number moving. That rests entirely on one claim -- that pairing `(x_next, F)`
and `(z, H)` into a single `MjData` load computes exactly what two loads did --
so it is asserted with `array_equal`, not `allclose`.

It also pins the trap. `mjd_transitionFD` restores the *state* but leaves
`sensordata` at its last perturbation, so the obvious implementation of
`observe` is wrong by an amount small enough to look like a tolerance problem.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from erp.io.paths import resolve_repo_path
from erp.models.base import DiscreteDynamics
from erp.sim.dynamics import MujocoDynamics
from erp.sim.mujoco import F_dyn, H_dyn, f_dyn, h_dyn, state_dim
from erp.sim.plant import blind_variant, warmup_to_rest

pytestmark = pytest.mark.mujoco

XML = "mechanical/mujoco_assets/MyPalletizer260/MyPalletizer260.xml"


@pytest.fixture(scope="module")
def blind() -> tuple[Any, Any]:
    return blind_variant(resolve_repo_path(XML))


@pytest.fixture(scope="module")
def dyn(blind) -> MujocoDynamics:
    return MujocoDynamics(*blind)


@pytest.fixture(scope="module")
def x_rest(blind) -> np.ndarray:
    model, data = blind
    q = np.deg2rad([10.0, 20.0, 30.0])
    return np.r_[warmup_to_rest(model, data, q), q]


# ------------------------------------------------- the contract

def test_mujoco_dynamics_satisfies_the_protocol(dyn: MujocoDynamics, blind) -> None:
    model, _ = blind
    checked: DiscreteDynamics = dyn  # a type error here is the real assertion
    assert checked.nx == state_dim(model) == 11
    assert checked.nz == model.nsensordata == 15
    assert checked.nu == model.nu == 3
    assert checked.dt == pytest.approx(0.002)


def test_the_shapes_are_what_the_filter_expects(dyn: MujocoDynamics, x_rest) -> None:
    u = np.zeros(dyn.nu)
    x_next, F = dyn.step(x_rest, u)
    z, H = dyn.observe(x_rest, u)
    assert x_next.shape == (dyn.nx,)
    assert F.shape == (dyn.nx, dyn.nx)
    assert z.shape == (dyn.nz,)
    assert H.shape == (dyn.nz, dyn.nx)
    for a in (x_next, F, z, H):
        assert a.dtype == np.float64


# ---------------------------------- the claim the whole phase rests on

@pytest.mark.parametrize("q_deg", [(0.0, 0.0, 0.0), (10.0, 20.0, 30.0), (-30.0, 5.0, 45.0)])
def test_step_is_bit_identical_to_F_dyn_then_f_dyn(blind, q_deg) -> None:
    """Not `allclose` -- equal. A moved digit moves the golden run."""
    model, data = blind
    q = np.deg2rad(q_deg)
    x = np.r_[warmup_to_rest(model, data, q), q]
    u = np.zeros(model.nu)

    F_ref = F_dyn(x, u, model, data)
    x_ref = f_dyn(x, u, model, data)
    x_next, F = MujocoDynamics(model, data).step(x, u)

    assert np.array_equal(F, F_ref)
    assert np.array_equal(x_next, x_ref)


@pytest.mark.parametrize("q_deg", [(0.0, 0.0, 0.0), (10.0, 20.0, 30.0), (-30.0, 5.0, 45.0)])
def test_observe_is_bit_identical_to_H_dyn_then_h_dyn(blind, q_deg) -> None:
    model, data = blind
    q = np.deg2rad(q_deg)
    x = np.r_[warmup_to_rest(model, data, q), q]
    u = np.zeros(model.nu)

    H_ref = H_dyn(x, u, model, data)
    z_ref = h_dyn(x, u, model, data)
    z, H = MujocoDynamics(model, data).observe(x, u)

    assert np.array_equal(H, H_ref)
    assert np.array_equal(z, z_ref)


def test_the_jacobian_comes_from_the_state_before_the_step(dyn: MujocoDynamics, x_rest) -> None:
    """`F` is df/dx at the *input* x, which is what makes it the right F.

    Pairing exists partly to make this unmissable: with separate calls nothing
    stops `f` being applied first and `F` then evaluated at the new state. The
    filter keeps running either way and diverges slowly.
    """
    u = np.zeros(dyn.nu)
    x_next, F = dyn.step(x_rest, u)
    assert np.array_equal(F, F_dyn(x_rest, u, dyn.model, dyn.data))
    assert not np.array_equal(F, F_dyn(x_next, u, dyn.model, dyn.data))


# ------------------------------------------------- the trap

def test_reading_sensordata_straight_after_transitionFD_is_wrong(blind, x_rest) -> None:
    """Why `observe` runs a second `mj_forward`, measured rather than asserted.

    `mjd_transitionFD` restores qpos/qvel/act -- which is why the `step`
    pairing works at all -- but leaves `sensordata` holding whatever its last
    finite-difference perturbation computed. Reading it directly gives a `z`
    wrong by ~4.3e-4. Against `sig_acc = 0.05` that is about 1% of one sigma:
    too small to look like a bug, big enough to move the frozen run.
    """
    import mujoco as mj

    from erp.sim.mujoco import _load

    model, data = blind
    u = np.zeros(model.nu)
    z_ref = h_dyn(x_rest, u, model, data)

    _load(model, data, x_rest, u)
    mj.mj_forward(model, data)
    H = np.zeros((model.nsensordata, state_dim(model)))
    mj.mjd_transitionFD(model, data, 1e-6, True, None, None, H, None)
    z_naive = np.array(data.sensordata, dtype=np.float64)  # <-- no restoring forward

    err = float(np.abs(z_naive - z_ref).max())
    assert err == pytest.approx(4.3e-4, rel=0.3)
    assert err > 0.0
    # And the state really was restored -- it is only the sensors that were not.
    assert np.allclose(np.r_[data.qpos, data.qvel, data.act][: model.nq], x_rest[: model.nq])

    # What the implementation does instead.
    z_fixed, H_fixed = MujocoDynamics(model, data).observe(x_rest, u)
    assert np.array_equal(z_fixed, z_ref)
    assert np.array_equal(H_fixed, H)


# ------------------------------------------------- construction

def test_a_nonpositive_eps_is_refused(blind) -> None:
    with pytest.raises(ValueError, match="eps"):
        MujocoDynamics(*blind, eps=0.0)


def test_repr_names_the_dimensions(dyn: MujocoDynamics) -> None:
    assert "nx=11" in repr(dyn)
    assert "nz=15" in repr(dyn)


# ------------------------------------- the gravity-only accelerometer
#
# `acelerometro="gravedad"` predicts an accelerometer from gravity and the
# velocity terms only (qacc := 0). It exists because the full prediction reads
# mj_forward's instantaneous qacc, which on this arm is ~100x more sensitive to
# a tiny state offset than gravity is to the pose: the filter then explains a
# 1-sigma static residual with a phantom acceleration and settles ~4 degrees
# off in J2/J3 (session 20261215-184753; see `observe_gravedad_with_jacobian`).

SIG_ACC, SIG_GYRO = 0.05, 0.005
P0_DIAG = np.array([np.deg2rad(1.0) ** 2] * 4 + [np.deg2rad(5.0) ** 2] * 4
                   + [np.deg2rad(0.5) ** 2] * 3)


def _at_rest(q_deg) -> np.ndarray:
    """The demo's x_rest: the PLANT warmed under the command, activation = command."""
    from erp.sim.plant import load_model

    model, data = load_model(resolve_repo_path(XML))
    q = np.deg2rad(q_deg)
    return np.r_[warmup_to_rest(model, data, q, 1000), q]


@pytest.fixture(scope="module")
def dyn_g(blind) -> MujocoDynamics:
    return MujocoDynamics(*blind, acelerometro="gravedad")


@pytest.mark.parametrize("q_deg", [(0.0, 0.0, 0.0), (3.0, 14.76, -0.08), (-30.0, 50.0, 20.0)])
def test_gravity_observe_agrees_with_the_full_one_at_rest(dyn, dyn_g, blind, q_deg) -> None:
    """At a settled pose qacc ~ 0, so dropping it must change ~nothing."""
    from erp.sensors.mujoco import rows_of

    model, _ = blind
    x = _at_rest(q_deg)
    u = np.zeros(model.nu)
    z, _ = dyn.observe(x, u)
    zg, _ = dyn_g.observe(x, u)
    acc = rows_of(model, "link1_acc", "link2_acc")
    other = np.setdiff1d(np.arange(model.nsensordata), acc)
    assert np.max(np.abs(zg[acc] - z[acc])) < 1e-6   # measured <= 2.8e-9 m/s^2
    assert np.array_equal(zg[other], z[other])   # gyros, framepos, touch: untouched


def test_gravity_accelerometer_does_not_see_the_activations(dyn, dyn_g, blind) -> None:
    """The activation acts only through qacc; with qacc := 0 its column is empty.
    The full model's is not -- that is the phantom-acceleration channel."""
    from erp.sensors.mujoco import rows_of

    model, _ = blind
    x = _at_rest((3.0, 14.76, -0.08))
    u = np.zeros(model.nu)
    acc = rows_of(model, "link1_acc", "link2_acc")
    act = slice(2 * model.nv, 2 * model.nv + model.na)
    _, H = dyn.observe(x, u)
    _, Hg = dyn_g.observe(x, u)
    assert np.max(np.abs(Hg[acc, act])) == 0.0
    assert np.max(np.abs(H[acc, act])) > 100.0   # m/s^2 per rad: measured 1676


def _settle_on(dyn_x: MujocoDynamics, blind, x0: np.ndarray, residual: float) -> np.ndarray:
    """EKF started AT the truth and fed h(truth) + `residual` on link1_acc y at
    100 Hz for 4 s. -> final error J1..J3, degrees."""
    from erp.estimators import EKF
    from erp.sensors.mujoco import make_R, rows_of
    from erp.sim.mujoco import make_Q

    model, _ = blind
    u = np.zeros(model.nu)
    rows = rows_of(model, "link1_acc", "link2_acc", "link1_gyro", "link2_gyro")
    ekf = EKF(x0.copy(), np.diag(P0_DIAG), make_Q(model, 12.0, 5e-3, 1e-4),
              make_R(model, SIG_ACC, SIG_GYRO), dyn_x)
    z = dyn_x.observe(x0, u)[0]
    z[rows_of(model, "link1_acc")[1]] += residual
    for k in range(2000):
        ekf.predict()
        if k % 5 == 4:
            ekf.update(z, rows)
    return np.asarray(np.rad2deg(ekf.x[:3] - x0[:3]))


def test_a_one_sigma_residual_does_not_move_the_gravity_filter(dyn_g, blind) -> None:
    err = _settle_on(dyn_g, blind, _at_rest((3.07, 14.76, -0.08)), SIG_ACC)
    assert np.max(np.abs(err[1:])) < 0.3   # measured 0.07 deg


def test_the_full_accelerometer_has_a_wrong_fixed_point(dyn, blind) -> None:
    """The falsification: the SAME 1-sigma residual, with the full prediction,
    walks J2 and J3 several degrees and leaves them there."""
    err = _settle_on(dyn, blind, _at_rest((3.07, 14.76, -0.08)), SIG_ACC)
    assert err[1] < -2.5   # measured -3.54 deg here (-3.73 on the FSR model)
    assert err[2] < -2.0   # measured -3.02


def test_an_unknown_accelerometer_is_refused(blind) -> None:
    with pytest.raises(ValueError, match="acelerometro"):
        MujocoDynamics(*blind, acelerometro="gravity")


def test_explicit_completo_is_the_default_bit_for_bit(dyn, blind, x_rest) -> None:
    explicit = MujocoDynamics(*blind, acelerometro="completo")
    u = np.zeros(explicit.nu)
    for a, b in zip(explicit.observe(x_rest, u), dyn.observe(x_rest, u), strict=True):
        assert np.array_equal(a, b)
    assert "acelerometro=completo" in repr(explicit)
