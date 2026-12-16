"""The MyPalletizer260's joint map, defined once, with its measured J3(J2) rule.

**Why this module exists (2026-12-14).** Until now the arm's map was written
out by hand in four places (``notebooks/mypalletizer260EKF.ipynb`` cell 7,
``notebooks/viewer.ipynb``, ``scripts/demo_teleop_real.py`` and
``software/tests/test_robot.py``), and only one of them -- the teleop demo --
attached the J3(J2) envelope. On the real arm the parallelogram makes J3's
range depend on J2 (measured in ``notebooks/Palletizer.ipynb``): with J2 at 84 deg, J3
cannot pass ~21 deg, though the API box allows 60. That is how the arm
behaves wherever it is commanded from, so the rule is attached here, by
default, and :class:`~erp.robot.mypalletizer.MyPalletizerArm` applies it even
to a map that was built without it.

The envelope itself stays DATA: ``data/processed/j2j3_envelope.csv``, fitted
by ``notebooks/Palletizer.ipynb`` from the hand-moved recordings in
``data/raw/``. Re-fitting it changes the rule everywhere at once, with no code
edit. It is a Git-LFS file; a checkout without LFS has a pointer in its place,
and :func:`load_envelope` then fails loudly rather than gating nothing.

What this does NOT do: the MuJoCo models keep per-joint boxes only (an XML
``range`` cannot express a coupling), so a simulated plant driven outside the
command path can still reach poses the real arm cannot. Everything that
commands an arm -- real or dry -- goes through :meth:`JointMap.check_setpoint`
or :meth:`JointMap.validate`, and those see the envelope.

English, like the rest of ``erp.robot``. Imports numpy, ``erp.robot.base`` and
``erp.io.paths`` (core-only) -- no mujoco, no pymycobot.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np

from erp.io.paths import resolve_repo_path
from erp.robot.base import CoupledLimit, JointMap

__all__ = [
    "ENVELOPE_RELATIVE",
    "PALLETIZER_API_IDS",
    "PALLETIZER_API_LIMITS_DEG",
    "PALLETIZER_NAMES",
    "load_envelope",
    "palletizer_joint_map",
]

PALLETIZER_NAMES: tuple[str, ...] = ("rot", "link1", "link2")
"""MuJoCo joint names, in the column order of every trajectory and ``ctrl``."""

PALLETIZER_API_IDS: tuple[int, ...] = (1, 2, 3)
"""API J1/J2/J3 <-> ``rot``/``link1``/``link2``. J4 is not modelled."""

PALLETIZER_API_LIMITS_DEG: Mapping[int, tuple[float, float]] = {
    1: (-162.0, 162.0),  # rot   / base
    2: (-2.0, 90.0),  # link1 / shoulder
    3: (-92.0, 60.0),  # link2 / elbow -- the box; the envelope is tighter
    4: (-180.0, 180.0),  # end effector, not modelled
}
"""Per-joint API boxes, degrees. The J3(J2) envelope is checked on top."""

ENVELOPE_RELATIVE: tuple[str, ...] = ("data", "processed", "j2j3_envelope.csv")
"""Repo-relative path of the measured envelope."""


def load_envelope(path: str | Path | None = None) -> CoupledLimit:
    """The measured J3(J2) envelope. ``path=None`` = the repo's.

    Raises ``FileNotFoundError`` when the file is absent and ``ValueError``
    when it does not parse -- which is what an un-pulled Git-LFS pointer
    does. Never returns "no envelope": a caller that wants the boxes alone
    says so with ``palletizer_joint_map(envelope=None)``.
    """
    p = resolve_repo_path(*ENVELOPE_RELATIVE) if path is None else Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p}: the J3(J2) envelope is missing. Run the fit in notebooks/Palletizer.ipynb, "
            "or `git lfs pull` if the file is an LFS pointer."
        )
    return CoupledLimit.from_csv(p)


def palletizer_joint_map(
    *, envelope: CoupledLimit | Literal["repo"] | None = "repo"
) -> JointMap:
    """The arm's :class:`JointMap`, with the J3(J2) rule attached by default.

    ``envelope="repo"`` loads ``data/processed/j2j3_envelope.csv``; a
    :class:`CoupledLimit` is used as given (tests, a re-fit under evaluation);
    ``None`` gives the API boxes alone -- only for code that converts angles
    and commands nothing, since :class:`MyPalletizerArm` re-attaches the
    envelope anyway.

    Signs and offsets are identity, verified physically; they stay explicit
    so a re-wired joint is changed here and caught by the guard.
    """
    coupled = load_envelope() if isinstance(envelope, str) else envelope
    return JointMap(
        names=PALLETIZER_NAMES,
        api_ids=PALLETIZER_API_IDS,
        signs=np.ones(3),
        offsets_deg=np.zeros(3),
        api_limits_deg=PALLETIZER_API_LIMITS_DEG,
        vmax_deg_s=120.0,
        j4_hold_deg=0.0,
        coupled=coupled,
    )
