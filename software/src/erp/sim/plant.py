"""Model loading, the blind variant, the rest equilibrium and the sensor layout.

Nothing here knows about sensors, ports or clocks: it takes a path and returns
MuJoCo objects. Like ``erp.sim.mujoco`` it calls the MuJoCo API directly, so
the same discipline applies: everything returned is wrapped in
``np.asarray(..., dtype=np.float64)``, ``int(...)`` or a concrete type, because
``mujoco`` ships no ``py.typed`` and an ``Any`` would otherwise reach the
estimator unnoticed by strict mypy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from erp.core.types import Array, IntArray

# MuJoCo objects are `Any` to mypy anyway (no py.typed); spelling it out makes
# the untyped boundary visible.
MjModel = Any
MjData = Any

__all__ = [
    "blind_variant",
    "distance_with_jacobian",
    "distances",
    "geoms_by_class",
    "load_model",
    "sensor_layout",
    "state_dim_of",
    "warmup_to_rest",
]

HOME_KEYFRAME = "home"

# Collision classes in the XMLs: the tool has contype=2 (`ee_collider`, and
# `fsr_cyl`/`fsr_tip` in the FSR model) and the solids that stop it have
# conaffinity=2 (floor, props). The rest of the arm is 0/0 and passes through
# everything, in the plant too.
TOOL_CLASS = 2
OBSTACLE_CLASS = 2
DIST_MAX_M = 0.05


def load_model(
    xml_path: str | Path, keyframe: str | None = HOME_KEYFRAME
) -> tuple[MjModel, MjData]:
    """Load the XML and return ``(model, data)``, optionally reset to a keyframe.

    ``keyframe=None`` skips the reset and leaves ``data`` at ``qpos0``. The
    palletizer's ``home`` keyframe uses ``act = 1.5693``, not 1.57, so the tendon
    equality holds exactly; with 1.57 the solver shoves the arm on the first
    step and the log records a transient that does not exist.
    """
    model = mj.MjModel.from_xml_path(str(xml_path))
    data = mj.MjData(model)
    if keyframe is not None:
        names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_KEY, i) for i in range(model.nkey)]
        if keyframe not in names:
            raise KeyError(f"the model has no keyframe {keyframe!r}; it has {names}")
        mj.mj_resetDataKeyframe(model, data, model.key(keyframe).id)
    return model, data


FLOOR_GEOM = "floor"


def blind_variant(
    xml_path: str | Path,
    keyframe: str | None = HOME_KEYFRAME,
    floor_collides: bool = False,
    joint_limits: bool = True,
) -> tuple[MjModel, MjData]:
    """The same XML with every actuator switched to ``dyntype="integrator"``.

    With the XML's ``<position>`` servos (``na = 0``) and ``ctrl = 0`` every
    joint is pulled to zero: the filter would "know" the arm returns home. As
    integrators, each servo gains an activation state (the effective setpoint)
    that holds still at ``ctrl = 0`` and that Q turns into a random walk. That
    activation is what the filter estimates in place of the command it never
    receives. ``na`` goes 0 -> 3 and ``nx`` 8 -> 11.

    Compiled through ``MjSpec``, NOT by editing XML text: the file has an
    ``<include>`` and relative mesh paths ``from_xml_string`` cannot resolve.
    Gains, forcerange and the ``<sensor>`` block stay identical, which is what
    makes ``h(x)`` comparable with the plant's log.

    ``floor_collides=False`` (default): the filter's floor does not collide. The
    plant keeps a solid floor, so an effector touching it is UNMODELLED dynamics,
    like the props. ``contype``/``conaffinity`` are cleared instead of deleting
    the geom, because deleting renumbers geoms that ``erp.viz.ghost`` and
    ``test_plant.py`` index.

    ``joint_limits=False`` removes the joint stops from the FILTER's model for
    the same reason: a stop switches on and off, and the finite-difference ``F``
    across that edge is not a linearisation. Only ``limited`` changes; the plant
    keeps its stops and ``ctrlrange``, ``JointMap.check_setpoint`` and the J3(J2)
    envelope still limit commands. Measured 2026-12-14 on a 53 s teleop session:
    link1's rest pose IS its lower stop, the estimate sat below 0 in 69% of
    ticks, and one predict at link1 = -7.3e-7 rad, -1 rad/s gave spectral radius
    of F **464.6**; the filter was lost 26 s later (52 deg error, NIS 79 000).
    Replayed without stops: radius 1.000, NIS mean 767 -> 22. Softer stops
    (``solref`` 0.1-1 s) measured the same as none.

    The default stays ``True`` because the golden run touches the same stop:
    ``False`` moves its ``XH_ekf`` beyond rtol=1e-12. Changing the default means
    regenerating the fixture. The teleop demos pass ``False``.

    -> (model, data)
    """
    spec = mj.MjSpec.from_file(str(xml_path))
    for actuator in spec.actuators:
        actuator.dyntype = mj.mjtDyn.mjDYN_INTEGRATOR
    if not joint_limits:
        for joint in spec.joints:
            joint.limited = mj.mjtLimited.mjLIMITED_FALSE
    if not floor_collides:
        floor = spec.geom(FLOOR_GEOM)
        if floor is not None:
            floor.contype = 0
            floor.conaffinity = 0
    model = spec.compile()
    data = mj.MjData(model)
    if keyframe is not None:
        names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_KEY, i) for i in range(model.nkey)]
        if keyframe in names:
            mj.mj_resetDataKeyframe(model, data, model.key(keyframe).id)
    return model, data


def geoms_by_class(model: MjModel) -> tuple[IntArray, IntArray]:
    """(tool, obstacles): geom ids by collision class.

    By class, not by name, so a new prop with conaffinity=2 is picked up on its
    own. Only the tool counts on the arm side, because it is the only part of
    the arm that collides IN THE PLANT; the links pass through solids in the
    truth too, so their penetration would not separate filter error from plant.
    """
    contype = np.asarray(model.geom_contype)
    conaff = np.asarray(model.geom_conaffinity)
    tool = np.flatnonzero(contype == TOOL_CLASS).astype(np.intp)
    obstacles = np.flatnonzero(conaff == OBSTACLE_CLASS).astype(np.intp)
    return tool, obstacles


def distances(
    model: MjModel,
    data: MjData,
    qpos: Array,
    tool: IntArray,
    obstacles: IntArray,
    dist_max: float = DIST_MAX_M,
) -> tuple[Array, Array]:
    """SIGNED distance from the tool to each obstacle at pose ``qpos``.

    Negative = penetration. Per obstacle, the minimum over the tool geoms; equal
    to the deepest ``contact.dist`` of ``mj_collision`` (``test_plant.py`` uses
    that as the oracle). Beyond ``dist_max`` it reports ``dist_max``, since
    ``mj_geomDistance`` does not search further.

    Kinematics only (``mj_kinematics``), so it works the same for the true and
    the estimated pose. ``data`` must be an MjData of its own; its ``qpos`` is
    written. ``normal`` is the unit vector out of the obstacle (the direction
    the tool would move to separate), world frame; zero if undefined.

    -> dist (n_obs,) m;  normal (n_obs, 3), world frame
    """
    nq = int(model.nq)
    data.qpos[:nq] = np.asarray(qpos, dtype=np.float64)[:nq]
    mj.mj_kinematics(model, data)
    dist = np.full(len(obstacles), float(dist_max))
    normal = np.zeros((len(obstacles), 3))
    fromto = np.zeros(6)
    for k, g_obs in enumerate(obstacles):
        for g in tool:
            d = float(mj.mj_geomDistance(model, data, int(g), int(g_obs), float(dist_max), fromto))
            if d < dist[k]:
                dist[k] = d
                # fromto = (point on the tool, point on the obstacle). Separated,
                # (from - to) already points outwards; inside it flips, and the
                # sign of d corrects it.
                v = fromto[:3] - fromto[3:]
                n = float(np.linalg.norm(v))
                normal[k] = np.sign(d) * v / n if n > 0.0 else 0.0
    return np.asarray(dist, dtype=np.float64), np.asarray(normal, dtype=np.float64)


def distance_with_jacobian(
    model: MjModel,
    data: MjData,
    x: Array,
    tool: IntArray,
    obstacles: IntArray,
    dist_max: float = 0.5,
) -> tuple[float, Array]:
    """``(d, D)``: the MINIMUM signed tool-obstacle distance and dd/dx.

    The scalar ``erp.estimators.EKFFSR`` uses. ``x`` is the FILTER state
    ``[qpos[:nv], qvel, act]`` and ``D`` takes its length, not the model's: the
    map is usually the plant (na = 0) and the filter the blind model (na = 3).

    The Jacobian is ANALYTIC: d is not smooth where the nearest obstacle
    changes, and a finite difference straddling that switch is meaningless.
    With n the outward normal and Jp the translational Jacobian of the witness
    point on the tool (``mj_jac``), ``dd/dq = n^T Jp``; velocity and activation
    do not move the distance.

    ``dist_max`` is large (0.5 m) on purpose: beyond it ``mj_geomDistance``
    saturates, D is zero, and an ON reading far from the surface would correct
    nothing. ``data`` must be an MjData of its own; its ``qpos`` is written.

    -> d (m, negative inside);  D (nx,) m per state unit, world frame
    """
    nv = int(model.nv)
    xa = np.asarray(x, dtype=np.float64)
    nx = xa.size
    data.qpos[:nv] = xa[:nv]
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)          # cdof and subtree_com, which mj_jac needs
    best, point, normal, body = float(dist_max), np.zeros(3), np.zeros(3), -1
    fromto = np.zeros(6)
    for g_obs in obstacles:
        for g in tool:
            d = float(mj.mj_geomDistance(model, data, int(g), int(g_obs), float(dist_max), fromto))
            if d < best:
                v = fromto[:3] - fromto[3:]
                n = float(np.linalg.norm(v))
                best, point = d, fromto[:3].copy()
                normal = np.sign(d) * v / n if n > 0.0 else np.zeros(3)
                body = int(model.geom_bodyid[int(g)])
    D = np.zeros(nx)
    if body >= 0:
        jacp = np.zeros((3, nv))
        mj.mj_jac(model, data, jacp, None, point, body)
        D[:nv] = normal @ jacp
    return float(best), np.asarray(D, dtype=np.float64)


def warmup_to_rest(model: MjModel, data: MjData, q_cmd: Array, warmup_steps: int = 100) -> Array:
    """``[qpos, qvel]`` (rad, rad/s) of the arm AT REST under setpoint ``q_cmd`` (3,) rad.

    Resets to ``home``, writes the setpoint and runs ``warmup_steps`` steps so the
    arm settles under its own weight. The filter's initial state must be THIS
    equilibrium, not zeros: with ``q = 0`` and activation 0 the servo exerts no
    force, gravity accelerates the arm and ``h(x0)`` gives ``link2_acc_x`` 4.1
    m/s^2 against 9.6 measured. The equilibrium gives 9.81.

    -> (2*nv,) in the order ``erp.sim.mujoco._load`` expects.
    """
    mj.mj_resetDataKeyframe(model, data, model.key(HOME_KEYFRAME).id)
    data.ctrl[:3] = q_cmd
    for _ in range(warmup_steps):
        mj.mj_step(model, data)
    return np.asarray(np.r_[data.qpos, data.qvel], dtype=np.float64)


def sensor_layout(model: MjModel) -> dict[str, slice]:
    """``{name: slice}`` into ``data.sensordata``, read from the model.

    Read rather than hand-written, because the XML decides the order and width
    of ``sensordata``: adding a sensor shifts every one below it, and fixed
    indices would keep returning numbers, from the wrong sensor. To index ``z``,
    ``R`` and rows of ``H`` together use ``erp.sensors.mujoco.rows_of``.
    """
    layout: dict[str, slice] = {}
    for i in range(model.nsensor):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_SENSOR, i)
        adr = int(model.sensor_adr[i])
        layout[str(name)] = slice(adr, adr + int(model.sensor_dim[i]))
    return layout


def state_dim_of(model: MjModel) -> int:
    """The model's ``nx``, ``2 * nv + na``; alias of ``erp.sim.mujoco.state_dim``.

    Positions live in the TANGENT space (``nv``, not ``nq``), which is what makes
    the finite-difference Jacobian valid.
    """
    return int(2 * model.nv + model.na)
