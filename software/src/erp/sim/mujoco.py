# software/src/erp/sim/mujoco.py
import mujoco as mj
import numpy as np


def state_dim(m: mj.MjModel) -> int:
    """nx de MuJoCo: posiciones en el espacio tangente (nv, no nq) + activaciones."""
    return int(2 * m.nv + m.na)

def _load(model: mj.MjModel, data: mj.MjData, x: np.ndarray, u: np.ndarray) -> None:
    """Estado del filtro -> MjData. mj_resetData primero para evitar estado residual."""
    nv, na = model.nv, model.na
    mj.mj_resetData(model, data)
    data.qpos[:nv] = x[:nv]
    data.qvel[:nv] = x[nv:2 * nv]
    if na:
        data.act[:na] = x[2 * nv:2 * nv + na]
    data.ctrl[:] = u

def _dump(model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """MjData -> vector de estado, en el mismo orden que espera _load."""
    nv, na = model.nv, model.na
    p = [data.qpos[:nv].copy(), data.qvel[:nv].copy()]
    if na:
        p.append(data.act[:na].copy())
    return np.concatenate(p)

def f_dyn(x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """x_{k+1} = f(x_k, u_k) -- un mj_step. -> (nx,)"""
    _load(model, data, x, u)
    mj.mj_step(model, data)
    return _dump(model, data)

def F_dyn(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> np.ndarray:
    """F = df/dx evaluado en (x, u) -- el bloque A de mjd_transitionFD."""
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    n = state_dim(model)
    F = np.zeros((n, n))
    mj.mjd_transitionFD(model, data, eps, True, F, None, None, None)
    return F

def h_dyn(x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """z = h(x, u) -- que leerian los sensores en el estado x con el control u."""
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    # Annotated and copied: data.sensordata is Any (mujoco has no py.typed) and
    # is a live view into MjData that the next mj_forward overwrites.
    z: np.ndarray = np.array(data.sensordata, dtype=np.float64)
    return z

def H_dyn(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> np.ndarray:
    """H = dh/dx -- el bloque C de mjd_transitionFD."""
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    H = np.zeros((model.nsensordata, state_dim(model)))
    mj.mjd_transitionFD(model, data, eps, True, None, None, H, None)
    return H

def step_with_jacobian(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """(x_{k+1}, F) desde UNA sola carga de MjData, en vez de dos.

    Equivale exactamente a `F_dyn(x, u)` seguido de `f_dyn(x, u)` -- verificado
    bit a bit, no `allclose`. Se puede compartir la carga porque
    `mjd_transitionFD` deja `qpos`/`qvel`/`act` como los encontro, asi que el
    `mj_step` de abajo arranca del estado nominal.

    Devolver el par junta las dos cosas que TIENEN que salir del mismo punto de
    linealizacion: F es df/dx evaluada en el x de ANTES del paso. Pedirlas por
    separado deja abierta la posibilidad de evaluarlas en x distintos, que es un
    bug que no se ve -- el filtro sigue corriendo y solo diverge de a poco.

    El ahorro de tiempo es real pero chico (~11% del predict): el costo lo pone
    `mjd_transitionFD`, que hace nx+1 evaluaciones internas, no la carga.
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
    """(z, H) desde UNA sola carga. Equivale a `H_dyn(x, u)` + `h_dyn(x, u)`.

    OJO CON EL SEGUNDO `mj_forward`, QUE NO ES REDUNDANTE. `mjd_transitionFD`
    restaura el ESTADO pero deja `sensordata` con lo que calculo en su ultima
    perturbacion. Leerlo directo despues da un z equivocado en 4.3e-4 -- contra
    un sig_acc de 0.05 es ~1% de sigma: chico como para parecer un problema de
    tolerancia y grande como para mover la corrida congelada. El `mj_forward`
    recalcula los sensores desde el estado ya restaurado.
    """
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    H = np.zeros((model.nsensordata, state_dim(model)))
    mj.mjd_transitionFD(model, data, eps, True, None, None, H, None)
    mj.mj_forward(model, data)
    z: np.ndarray = np.array(data.sensordata, dtype=np.float64)
    return z, H


def _h_gravedad(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData
) -> np.ndarray:
    """`h(x, u)` con `qacc := 0` antes de la etapa de aceleracion. -> (nsensordata,)

    `mj_forward` calcula todo (posicion, velocidad, restricciones); despues se
    pone `qacc` en cero y se rehacen `mj_rnePostConstraint` (las `cacc` de los
    cuerpos) y `mj_sensorAcc` (los sensores de aceleracion). Lo que queda en un
    acelerometro es la gravedad mas los terminos de velocidad (centripeta y
    Coriolis, de `qvel`); lo que se va es la aceleracion instantanea del
    balance de fuerzas. Giroscopos y sensores de posicion/velocidad no cambian.
    """
    _load(model, data, x, u)
    mj.mj_forward(model, data)
    data.qacc[:] = 0.0
    mj.mj_rnePostConstraint(model, data)
    mj.mj_sensorAcc(model, data)
    z: np.ndarray = np.array(data.sensordata, dtype=np.float64)
    return z


def observe_gravedad_with_jacobian(
    x: np.ndarray, u: np.ndarray, model: mj.MjModel, data: mj.MjData, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """(z, H) con el acelerometro de GRAVEDAD: `qacc := 0` en la prediccion.

    POR QUE EXISTE. Con `observe_with_jacobian` el acelerometro lee el `qacc`
    instantaneo de `mj_forward`, y en el brazo ese `qacc` es ~100 veces mas
    sensible a un corrimiento chico del estado que la gravedad a la pose: el
    servo tiene kp/M ~ 9000 s^-2 y el tendon del paralelogramo (`solref` 0.004)
    tira de la junta `act`, casi sin masa (M = 1e-4). Medido 2026-12-15 en la
    sesion `20261215-184753` del brazo real:

    - En la pose verdadera (J2 14.76, J3 -0.08 grados) el valor singular
      blanqueado mas chico de H, la direccion "J2 y J3 juntas mas las
      activaciones", es 9.7 contra 62 715 el mayor: un sigma de acelerometro
      vale ~6 grados de pose.
    - Arrancado EN la verdad y alimentado con h(verdad) + 0.05 m/s^2 (1 sigma)
      en `link1_acc` y, el EKF camina a J2 -3.7, J3 -3.2 grados en ~1 s y se
      queda. Con Q o Huber distintos, casi igual.
    - En ese estado `mj_forward` da qacc = -11 / +16 rad/s^2, pero dejado
      correr el modelo se asienta moviendose 0.04 grados: la aceleracion
      fantasma nunca se vuelve un movimiento que vean los giroscopos.

    Con esta `h` el mismo 1 sigma mueve 0.07 grados, y la sesion rehecha pasa
    de 3.13 / 3.38 a 2.14 / 1.14 grados RMS en J2 / J3. Lo que se pierde: la
    aceleracion tangencial REAL durante un movimiento queda sin modelar, y
    sube el NIS mientras el brazo se mueve.

    H por diferencias finitas CENTRADAS de esta misma `h`. `mjd_transitionFD`
    no sirve: deriva la `h` con el `qacc` entero. Cuesta 2*nx + 1 evaluaciones,
    ~280 us contra ~80 us de `observe_with_jacobian` en este modelo.
    """
    xa = np.asarray(x, dtype=np.float64)
    n = state_dim(model)
    H = np.zeros((model.nsensordata, n))
    for j in range(n):
        xp = xa.copy()
        xp[j] += eps
        xm = xa.copy()
        xm[j] -= eps
        H[:, j] = (_h_gravedad(xp, u, model, data) - _h_gravedad(xm, u, model, data)) / (2 * eps)
    # La nominal AL FINAL: deja el MjData en x, como `observe_with_jacobian`.
    z = _h_gravedad(xa, u, model, data)
    return z, H


def linearize(
    model: mj.MjModel,
    data: mj.MjData,
    x_op: np.ndarray,
    u_op: np.ndarray,
    eps: float = 1e-6,
    centered: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A, B, C, D en el punto de operacion (x_op, u_op)."""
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
    """Q matrix for discrete white noise acceleration (DWNA).

    `dt` defaults to `model.opt.timestep`. DWNA is NOT schedule invariant, so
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