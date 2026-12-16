"""The only module that calls the MuJoCo API for the dynamics.

Every function returns plain float64 arrays (or ints), so no ``Any`` from the
untyped ``mujoco`` package leaks into the estimator. The filter state is
``[qpos[:nv], qvel[:nv], act[:na]]``: positions live in the tangent space
(``nv``, not ``nq``), which is what makes the finite-difference Jacobians valid.
"""

import mujoco as mj
import numpy as np


def state_dim(m: mj.MjModel) -> int:
    """MuJoCo's nx: tangent-space positions (nv, not nq) + velocities + activations."""
    return int(2 * m.nv + m.na)


def _load(model: mj.MjModel, data: mj.MjData, x: np.ndarray, u: np.ndarray) -> None:
    """Filter state -> MjData. ``mj_resetData`` first, so no residual state leaks."""
    nv, na = model.nv, model.na
    mj.mj_resetData(model, data)
    data.qpos[:nv] = x[:nv]
    data.qvel[:nv] = x[nv:2 * nv]
    if na:
        data.act[:na] = x[2 * nv:2 * nv + na]
    data.ctrl[:] = u


def _dump(model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """MjData -> state vector, in the order ``_load`` expects."""
    nv, na = model.nv, model.na
    p = [data.qpos[:nv].copy(), data.qvel[:nv].copy()]
    if na:
        p.append(data.act[:na].copy())
    return np.concatenate(p)


def f_dyn(x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """x_{k+1} = f(x_k, u_k): one ``mj_step``. -> (nx,)"""
    _load(model, data, x, u)
    mj.mj_step(model, data)
    return _dump(model, data)


def F_dyn(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> np.ndarray:
    """F = df/dx at (x, u): the A block of ``mjd_transitionFD``."""
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    n = state_dim(model)
    F = np.zeros((n, n))
    mj.mjd_transitionFD(model, data, eps, True, F, None, None, None)
    return F


def h_dyn(x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """z = h(x, u): what the sensors would read in state x under control u."""
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    # Copied: data.sensordata is Any (mujoco has no py.typed) and is a live view
    # that the next mj_forward overwrites.
    z: np.ndarray = np.array(data.sensordata, dtype=np.float64)
    return z


def H_dyn(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> np.ndarray:
    """H = dh/dx: the C block of ``mjd_transitionFD``."""
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    H = np.zeros((model.nsensordata, state_dim(model)))
    mj.mjd_transitionFD(model, data, eps, True, None, None, H, None)
    return H


def step_with_jacobian(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """(x_{k+1}, F) from ONE MjData load instead of two.

    Bit-identical to ``F_dyn`` followed by ``f_dyn``: ``mjd_transitionFD``
    restores ``qpos``/``qvel``/``act``, so the ``mj_step`` below starts from the
    nominal state. Returning the pair guarantees both come from the same
    linearisation point (F is df/dx at the x *before* the step); asking for them
    separately allows evaluating them at different x, a bug that does not crash
    but slowly diverges. The time saved is small (~10%): ``mjd_transitionFD``'s
    nx+1 internal evaluations are the real cost.
    """
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    n = state_dim(model)
    F = np.zeros((n, n))
    mj.mjd_transitionFD(model, data, eps, True, F, None, None, None)
    mj.mj_step(model, data)
    return _dump(model, data), F


def observe_with_jacobian(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """(z, H) from ONE load. Equivalent to ``H_dyn`` + ``h_dyn``.

    THE SECOND ``mj_forward`` IS NOT REDUNDANT. ``mjd_transitionFD`` restores the
    state but leaves ``sensordata`` at its last finite-difference perturbation;
    reading it directly gives a z wrong by 4.3e-4 (~1% of sig_acc, small enough
    to look like a tolerance problem, large enough to move the golden run).
    """
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    H = np.zeros((model.nsensordata, state_dim(model)))
    mj.mjd_transitionFD(model, data, eps, True, None, None, H, None)
    mj.mj_forward(model, data)
    z: np.ndarray = np.array(data.sensordata, dtype=np.float64)
    return z, H


def _h_gravity(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData
) -> np.ndarray:
    """``h(x, u)`` with ``qacc := 0`` before the acceleration stage. -> (nsensordata,)

    After ``mj_forward``, ``qacc`` is zeroed and ``mj_rnePostConstraint`` (body
    ``cacc``) and ``mj_sensorAcc`` are re-run. An accelerometer then reads
    gravity plus the velocity terms (centripetal, Coriolis); the instantaneous
    acceleration from the force balance is gone. Gyros and position/velocity
    sensors are unchanged.
    """
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    data.qacc[:] = 0.0
    mj.mj_rnePostConstraint(model, data)
    mj.mj_sensorAcc(model, data)
    z: np.ndarray = np.array(data.sensordata, dtype=np.float64)
    return z


def observe_gravity_with_jacobian(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """(z, H) with the GRAVITY accelerometer: ``qacc := 0`` in the prediction.

    Why it exists: with ``observe_with_jacobian`` the accelerometer reads
    ``mj_forward``'s instantaneous ``qacc``, which on this arm is ~100x more
    sensitive to a small state offset than gravity is to the pose (servo
    kp/M ~ 9000 s^-2, plus the parallelogram tendon, ``solref`` 0.004, pulling on
    the near-massless ``act`` joint). Measured 2026-12-15 on real session
    ``20261215-184753``:

    - At the true pose the smallest whitened singular value of H (J2 and J3
      together plus the activations) is 9.7 against 62 715: one accelerometer
      sigma is worth ~6 degrees of pose.
    - Started AT the truth and fed h(truth) + 1 sigma on the y row of ``link1_acc``, the EKF
      walks to J2 -3.7, J3 -3.2 degrees in ~1 s and stays there; the phantom
      acceleration never becomes a motion the gyros could see.

    With this ``h`` the same 1 sigma moves 0.07 degrees, and the replayed session
    goes from 3.13 / 3.38 to 2.14 / 1.14 degrees RMS on J2 / J3. The cost: real
    tangential acceleration during motion is unmodelled, so NIS rises while the
    arm moves.

    H is by CENTRED finite differences of this same ``h`` (``mjd_transitionFD``
    would differentiate the full-``qacc`` ``h``): 2*nx + 1 evaluations, ~280 us
    against ~80 us for ``observe_with_jacobian`` on this model.
    """
    xa = np.asarray(x, dtype=np.float64)
    n = state_dim(model)
    H = np.zeros((model.nsensordata, n))
    for j in range(n):
        xp = xa.copy()
        xp[j] += eps
        xm = xa.copy()
        xm[j] -= eps
        H[:, j] = (_h_gravity(xp, u, model, data) - _h_gravity(xm, u, model, data)) / (2 * eps)
    # Nominal LAST: leaves MjData at x, like `observe_with_jacobian`.
    z = _h_gravity(xa, u, model, data)
    return z, H


def linearize(
    model: mj.MjModel,
    data: mj.MjData,
    x_op: np.ndarray,
    u_op: np.ndarray,
    eps: float = 1e-6,
    centered: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A, B, C, D at the operating point (x_op, u_op)."""
    _load(model, data, x_op, u_op)
    mj.mj_forward(model, data)
    n, nu, ns = state_dim(model), model.nu, model.nsensordata
    A = np.zeros((n, n))
    B = np.zeros((n, nu))
    C = np.zeros((ns, n))
    D = np.zeros((ns, nu))
    mj.mjd_transitionFD(model, data, eps, centered, A, B, C, D)
    return A, B, C, D


def make_Q(
    model: mj.MjModel,
    sig_alpha: float,
    sig_act: float,
    sig_cm: float = 0.0,
    dt: float | None = None,
) -> np.ndarray:
    """Q for discrete white noise acceleration (DWNA), from per-step sigmas.

    ``dt`` defaults to ``model.opt.timestep``. DWNA is NOT schedule invariant, so
    the result is only valid at the step it was built for.
    """
    dt_s = float(model.opt.timestep) if dt is None else float(dt)
    nv, na, nx = model.nv, model.na, state_dim(model)
    G = np.zeros((nx, nv))
    for j in range(nv):
        G[j, j] = dt_s ** 2 / 2
        G[nv + j, j] = dt_s

    Q = G @ (sig_alpha ** 2 * np.eye(nv)) @ G.T
    for j in range(na):
        Q[2 * nv + j, 2 * nv + j] = sig_act ** 2

    for j in range(na):
        e = np.zeros(nx)
        e[j] = 1.0              # q_j
        e[2 * nv + j] = 1.0     # a_j, same sign -> force kp*(a-q) invariant
        Q = Q + sig_cm ** 2 * np.outer(e, e)

    return np.asarray(Q + np.eye(nx) * 1e-18, dtype=np.float64)
