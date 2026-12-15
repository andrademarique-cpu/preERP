"""The real arm, over pymycobot. Constructing one opens a serial port."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from erp.core.types import Array
from erp.robot.base import ArmInterface, JointMap
from erp.robot.palletizer import load_envelope

__all__ = ["ArmTransport", "MyPalletizerArm"]


class ArmTransport(Protocol):
    """What :class:`MyPalletizerArm` needs from a pymycobot handle.

    Stated here because pymycobot is untyped and optional, so this is the only
    written record of the surface this module depends on. It is also what the
    tests implement in place of the real library.

    ``close`` is deliberately **not** part of it: which of ``close``,
    ``disconnect`` or ``_serial_port`` the real class exposes is exactly the
    question :meth:`MyPalletizerArm.close` has to answer at runtime.
    """

    def send_radians(self, rad: list[float], speed: int) -> None: ...

    def send_angles(self, deg: list[float], speed: int) -> None: ...

    def get_angles(self) -> Any: ...


class MyPalletizerArm(ArmInterface):
    """Real arm via pymycobot. Only instantiated when you ask for one.

    **Writing.** ``send_radians`` by default: it writes and returns. Neither
    it nor ``send_angles`` consumes a reply, so if the firmware answers a
    setpoint anyway the bytes sit in the input buffer, and the next
    ``get_angles()`` reads that stale frame, fails pymycobot's genre check and
    returns ``-1`` (after waiting up to 0.15 s on Windows, ``common.read``).
    ``scripts/registro_teleop_real.py`` counts those failures on the arm.

    **Correction, 2026-12-14, read in pymycobot 4.0.7:** this docstring used to
    say that ``send_angles`` passes ``has_reply=True`` and BLOCKS. That is true
    of the generic ``CommandGenerator.send_angles``, but
    ``MyPalletizer260.send_angles`` overrides it and sends without
    ``has_reply``, exactly like ``send_radians``. So ``blocking_send=True``
    does **not** keep the protocol synchronised on this arm; it only changes
    which method writes the same bytes.

    ``MyPalletizer260`` has no ``set_fresh_mode`` (``MyCobot280`` does), so
    setpoints can QUEUE in the firmware rather than replace one another, and
    the backlog accumulates over a run. There is no host-side fix. That is why
    the lag between command and motion is **measured**, at ~395 ms on this
    arm, rather than assumed absent.

    Parameters
    ----------
    port:
        Serial device, e.g. ``"COM6"``. Ignored when ``transport`` is given.
    jmap:
        Joint map. Commands arrive in model radians and leave in API degrees.
        **The J3(J2) envelope always applies on this arm** (2026-12-14): a map
        without one (``jmap.coupled is None``) gets the measured envelope from
        ``data/processed/j2j3_envelope.csv`` attached here, before any port
        opens, and ``self.jmap`` is that map. If the file is missing or not
        ready, construction fails. It is how the arm behaves physically, so no
        caller -- notebook, script or test -- can command it without the rule.
        Build the map with :func:`erp.robot.palletizer.palletizer_joint_map`
        so pre-flight :meth:`JointMap.validate` sees the same rule.
    speed:
        API speed scale, 1..100. A firmware scale, not deg/s.
    baudrate:
        Passed through to pymycobot.
    blocking_send:
        Use ``send_angles`` instead of ``send_radians``. On ``MyPalletizer260``
        in pymycobot 4.0.7 neither waits for a reply (see above).
    transport:
        An already-constructed pymycobot handle, used instead of building one.
        This is the seam the tests drive, the same way ``SerialIMUSensor``
        takes a ``transport`` instead of opening a port.
    """

    def __init__(
        self,
        port: str | None,
        jmap: JointMap,
        *,
        speed: int = 100,
        baudrate: str = "115200",
        blocking_send: bool = False,
        transport: ArmTransport | None = None,
    ) -> None:
        # The rule always applies here; see `jmap` above.
        if jmap.coupled is None:
            jmap = replace(jmap, coupled=load_envelope())
        # Before anything can open a port. An envelope with one recording per
        # side has no measured margin and, in its flat zone, carries the value
        # reached by pushing hard -- ~4 deg past where the stop is met gently.
        # Good enough for a dry run, not for this arm.
        if jmap.coupled is not None and not jmap.coupled.ready:
            raise ValueError(
                "the J3(J2) envelope is not ready to gate the real arm: "
                f"{jmap.coupled.not_ready_reason} ({jmap.coupled.source or 'envelope'}). "
                "Repeat the recordings (docs/j2j3_envelope_handoff.md) and re-export it."
            )
        if transport is None:
            if port is None:
                raise ValueError("give either a port or a transport")
            # Imported here, not at module scope: pymycobot is in the [app]
            # extra, and importing `erp.robot` must not require it.
            from pymycobot import MyPalletizer260

            transport = MyPalletizer260(port, baudrate=baudrate)
        self.mc: ArmTransport = transport
        self.jmap = jmap
        self.speed = int(speed)
        self.blocking_send = bool(blocking_send)
        self._closed = False
        self.name = f"MyPalletizerArm({port}, speed={speed}, blocking_send={blocking_send})"

    def send(self, q_rad: npt.ArrayLike, speed: int | None = None) -> None:
        """Command one setpoint, given as (n,) model radians.

        :meth:`JointMap.check_setpoint` runs first: pymycobot validates no
        angle in this class (see :class:`JointMap`), so this is the last check
        before the firmware. A rejected setpoint writes nothing to the port.
        """
        deg = self.jmap.check_setpoint(q_rad)
        sp = self.speed if speed is None else int(speed)
        if self.blocking_send:
            self.mc.send_angles([float(d) for d in deg], sp)
        else:
            # send_radians converts to degrees internally, so we hand it the
            # API degrees expressed in radians and the conversion back is exact.
            self.mc.send_radians([float(r) for r in np.deg2rad(deg)], sp)

    def read(self) -> Array | None:
        """(4,) API degrees, or ``None`` if the reply did not come or came short.

        ``get_angles`` returns ``-1`` on error, which is why the type is
        checked before the length: an int has no ``len``.
        """
        a = self.mc.get_angles()
        if not isinstance(a, list | tuple) or len(a) < 3:
            return None
        out = np.zeros(4)
        out[: min(4, len(a))] = a[:4]
        return np.asarray(out, dtype=np.float64)

    def close(self) -> None:
        """Release the serial port, idempotently.

        The notebook reached into ``mc._serial_port`` behind a bare
        ``except Exception``, which closes the port when that private
        attribute happens to exist and silently does nothing when it does not
        -- leaving the device held until the interpreter exits.

        This tries the public method first and keeps the private attribute
        only as a fallback. Verified 2026-12-14 against pymycobot 4.0.7
        (installed in both envs): ``MyPalletizer260`` has ``close()``, which
        closes ``_serial_port``, so the first branch is the one taken. The
        fallback stays for other transports. A close which finds no way to
        release the port says so instead of passing silently.
        """
        if self._closed:
            return
        for name in ("close", "disconnect"):
            method = getattr(self.mc, name, None)
            if callable(method):
                method()
                self._closed = True
                return
        port = getattr(self.mc, "_serial_port", None)
        if port is not None and callable(getattr(port, "close", None)):
            port.close()
            self._closed = True
            return
        raise RuntimeError(
            f"{type(self.mc).__name__} exposes no close(), disconnect() or "
            "_serial_port to release; the port is still held"
        )
