"""The single window of the teleop demos: 3D scene, plots and panel in ONE window.

A ``QMainWindow`` with the scene in the centre and the plots and control panel in
dockable panes (``QDockWidget``) that can be moved, tabbed, floated, and shown
again from the "View" menu.

WHY NOT MUJOCO'S PASSIVE VIEWER. ``launch_passive`` opens a GLFW window Qt cannot
contain. Here the scene is rendered off-screen with ``mujoco.Renderer`` and
painted into a Qt widget. Measured on machine A (2026-12-09), ghost included:
0.53 ms per frame at 640x480, 1.00 ms at 960x540, 1.36 ms at 1280x720, so the
scene is redrawn every tick.

  - KEY RELEASE IS REPORTED. The viewer's ``key_callback`` only reported presses;
    Qt reports releases, so a joint moves WHILE its key is held and stops on
    release or when the window loses focus.
  - NO KEY COLLIDES WITH A SHORTCUT (every letter was a viewer shortcut).
  - LOST: Ctrl+drag perturbation and the viewer menus. The camera works as in
    MuJoCo's viewer: left button rotates, right translates, wheel or middle
    button zooms, Shift switches axis. Double click resets the camera.

THE GHOST is drawn as before: ``draw_ghost(..., append=True)`` after
``update_scene``. The render context is the PLANT's, so the ``dataid`` trap
(2 * ``geom_dataid``) stays solved in ``erp.viz.ghost``.

RENDER SIZE. ``mujoco.Renderer`` accepts at most the model's offscreen framebuffer
(``<global offwidth offheight>``, 1280x720 in ``scene.xml``); beyond that the
image is scaled. On resize the renderer is rebuilt only once the size has been
still for ``REBUILD_MS``, and the old one is CLOSED first: a second ``Renderer``
in the same process draws black while the first is open.

No tests (needs a screen). Not linted by CI: run ``ruff`` by hand.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import mujoco as mj
import numpy as np
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt

# How long the widget size must stay still before rebuilding the renderer, ms.
REBUILD_MS = 150

# Wheel sensitivity, as in MuJoCo's viewer (simulate.cc).
WHEEL_ZOOM = 0.05

# Initial camera (and double click): `overview_cam`'s viewpoint from the XML, as a
# FREE camera so it can be rotated. `mjv_defaultFreeCamera` alone sits too close
# on this model. Degrees and metres, world frame.
CAMERA_AZIMUTH = 135.0
CAMERA_ELEVATION = -25.0
CAMERA_DISTANCE = 0.9
CAMERA_HEIGHT = 0.15        # z of the look-at point


def initial_camera(model: Any, cam: Any) -> None:
    """Put ``cam`` at the demo's initial camera (see CAMERA_*)."""
    mj.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [float(model.stat.center[0]), float(model.stat.center[1]), CAMERA_HEIGHT]
    cam.distance = CAMERA_DISTANCE
    cam.azimuth = CAMERA_AZIMUTH
    cam.elevation = CAMERA_ELEVATION


def _pos(ev: Any) -> tuple[float, float]:
    """Mouse position in widget pixels. PyQt5 has ``pos``, Qt6 ``position``."""
    p = ev.position() if hasattr(ev, "position") else ev.pos()
    return float(p.x()), float(p.y())


class SceneView(QtWidgets.QWidget):
    """The MuJoCo scene, rendered off-screen and painted as an image.

    ``render(overlay)`` draws a frame: ``update_scene`` on ``data`` with the
    widget's camera, then ``overlay(scene)`` adds whatever it wants (the ghost).
    ``texts`` is drawn on top, in the corners.
    """

    def __init__(self, model: Any, data: Any) -> None:
        super().__init__()
        self.model = model
        self.data = data
        self.cam = mj.MjvCamera()
        initial_camera(model, self.cam)
        self.opt = mj.MjvOption()
        self.texts: dict[str, str] = {}
        self._max = (int(model.vis.global_.offwidth), int(model.vis.global_.offheight))
        self._renderer: Any = None
        self._size = (0, 0)
        self._rgb: Any = None          # the QImage points into this buffer: kept alive
        self._img: Any = None
        self._last: tuple[float, float] | None = None
        self._rebuild = QtCore.QTimer(self)
        self._rebuild.setSingleShot(True)
        self._rebuild.timeout.connect(self._close_renderer)
        self.setMinimumSize(320, 240)
        # No focus of its own: keys are handled by the whole window (see
        # `TeleopWindow.eventFilter`), and a focused widget would only hide them.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._font = QtGui.QFont("Consolas", 10)
        self._font.setStyleHint(QtGui.QFont.StyleHint.Monospace)

    # -- render ---------------------------------------------------------------

    def _target_size(self) -> tuple[int, int]:
        """Widget size, clipped to the framebuffer with the same aspect ratio."""
        w, h = max(1, self.width()), max(1, self.height())
        s = min(1.0, self._max[0] / w, self._max[1] / h)
        return max(1, int(w * s)), max(1, int(h * s))

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def render(self, overlay: Callable[[Any], None] | None = None) -> None:
        """One frame. ``overlay(scene)`` runs after ``update_scene``."""
        if self._renderer is None:
            self._size = self._target_size()
            self._renderer = mj.Renderer(self.model, height=self._size[1], width=self._size[0])
        r = self._renderer
        r.update_scene(self.data, self.cam, self.opt)
        if overlay is not None:
            overlay(r.scene)
        self._rgb = np.ascontiguousarray(r.render())
        h, w = self._rgb.shape[:2]
        self._img = QtGui.QImage(self._rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888)
        self.update()

    def resizeEvent(self, ev: Any) -> None:
        # Rebuilt only once the size settles; until then the old frame is scaled.
        if self._renderer is not None and self._target_size() != self._size:
            self._rebuild.start(REBUILD_MS)
        super().resizeEvent(ev)

    def paintEvent(self, ev: Any) -> None:
        p = QtGui.QPainter(self)
        try:
            if self._img is None:
                p.fillRect(self.rect(), QtGui.QColor(0, 0, 0))
            else:
                p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
                p.drawImage(self.rect(), self._img)
            p.setFont(self._font)
            for where, text in self.texts.items():
                if text:
                    self._paint_text(p, where, text)
        finally:
            p.end()

    def _paint_text(self, p: Any, where: str, text: str) -> None:
        """Text in a corner ('bottom_left' | 'top_right'), on a dark background."""
        margin, pad = 10, 6
        box = p.fontMetrics().boundingRect(
            QtCore.QRect(0, 0, self.width(), self.height()),
            int(Qt.AlignmentFlag.AlignLeft), text,
        )
        box.adjust(-pad, -pad, pad, pad)
        if where == "top_right":
            box.moveTopRight(QtCore.QPoint(self.width() - margin, margin))
        else:
            box.moveBottomLeft(QtCore.QPoint(margin, self.height() - margin))
        p.fillRect(box, QtGui.QColor(0, 0, 0, 150))
        p.setPen(QtGui.QColor(235, 235, 235))
        p.drawText(box.adjusted(pad, pad, -pad, -pad),
                   int(Qt.AlignmentFlag.AlignLeft), text)

    # -- camera ---------------------------------------------------------------

    def _move(self, action: Any, dx: float, dy: float) -> None:
        """Move the free camera. ``dx``, ``dy``: mouse motion as fractions of the
        widget HEIGHT, as in MuJoCo's viewer.

        mujoco 3.11 dropped ``scn`` from ``mjv_moveCamera``: the signature is
        ``(m, action, reldx, reldy, cam)``. Passing the scene (as older 3.x and
        ``simulate.cc`` do) raises ``TypeError`` INSIDE the Qt handler: the demo
        keeps running, the error only reaches the console, and the camera never
        moves.
        """
        mj.mjv_moveCamera(self.model, int(action), dx, dy, self.cam)
        self.update()

    def mousePressEvent(self, ev: Any) -> None:
        self._last = _pos(ev)

    def mouseReleaseEvent(self, ev: Any) -> None:
        self._last = None

    def mouseMoveEvent(self, ev: Any) -> None:
        if self._last is None:
            return
        x, y = _pos(ev)
        h = max(1.0, float(self.height()))
        dx, dy = (x - self._last[0]) / h, (y - self._last[1]) / h
        self._last = (x, y)
        buttons = ev.buttons()
        shift = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        m = mj.mjtMouse
        if buttons & Qt.MouseButton.LeftButton:
            action = m.mjMOUSE_ROTATE_H if shift else m.mjMOUSE_ROTATE_V
        elif buttons & Qt.MouseButton.RightButton:
            action = m.mjMOUSE_MOVE_H if shift else m.mjMOUSE_MOVE_V
        elif buttons & Qt.MouseButton.MiddleButton:
            action = m.mjMOUSE_ZOOM
        else:
            return
        self._move(action, dx, dy)

    def wheelEvent(self, ev: Any) -> None:
        steps = ev.angleDelta().y() / 120.0
        self._move(mj.mjtMouse.mjMOUSE_ZOOM, 0.0, -WHEEL_ZOOM * steps)

    def mouseDoubleClickEvent(self, ev: Any) -> None:
        initial_camera(self.model, self.cam)

    def shutdown(self) -> None:
        self._rebuild.stop()
        self._close_renderer()


class TeleopWindow(QtWidgets.QMainWindow):
    """The scene in the centre; plots on the right and panel below, dockable.

    THE KEYBOARD BELONGS TO THE WHOLE WINDOW: an application event filter takes
    the demo's keys before the focused widget. Joint keys (``keymap``) move WHILE
    held: ``press`` on press, ``release`` on release, auto-repeat ignored.
    ``others`` go to ``on_key``. Digits yield to a focused text box (angles are
    typed there); letters do not, because a release swallowed by the box would
    leave the joint running.

    On losing focus the window calls ``release_all``: the release of a key held
    at that moment goes to another application, never to this one.
    """

    def __init__(
        self,
        view: SceneView,
        *,
        title: str,
        keymap: dict[int, tuple[int, float]],
        others: Sequence[int],
        digits: Sequence[int],
        press: Callable[[int, float], None],
        release: Callable[[int, float], None],
        release_all: Callable[[], None],
        on_key: Callable[[int], None],
        plots: Sequence[Any] = (),
        panel: Any = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(title)
        self.view = view
        self.setCentralWidget(view)
        self._keymap = dict(keymap)
        self._others = set(others)
        self._digits = set(digits)
        self._press = press
        self._release = release
        self._release_all = release_all
        self._on_key = on_key
        self.closed = False

        view_menu = self.menuBar().addMenu("View")
        self.docks: list[Any] = []
        right = Qt.DockWidgetArea.RightDockWidgetArea
        # Plots on the right: the per-link ones tabbed together (each is a
        # 3 x n_kinds grid and stacked they would be squashed), joints + NIS (and
        # contact, tabbed with it) below.
        links = [w for w in plots if not _is_joints(w) and not _is_contact(w)]
        rest = [w for w in plots if _is_joints(w) or _is_contact(w)]
        # Order matters: FIRST split the area in two, THEN tab. Tabbing first,
        # `splitDockWidget` on a tabbed dock puts it in the same group.
        d_links = [self._dock(w, right, view_menu) for w in links]
        d_rest = [self._dock(w, right, view_menu) for w in rest]
        if d_links and d_rest:
            self.splitDockWidget(d_links[0], d_rest[0], Qt.Orientation.Vertical)
        for group in (d_links, d_rest):
            for d in group[1:]:
                self.tabifyDockWidget(group[0], d)
            if group:
                group[0].raise_()
        if panel is not None:
            self._dock(panel, Qt.DockWidgetArea.BottomDockWidgetArea, view_menu)
        if plots:
            # Scene and plots share the width roughly half and half.
            self.resizeDocks([d for d in self.docks if d.widget() in plots][:1],
                             [760], Qt.Orientation.Horizontal)

        app = QtWidgets.QApplication.instance()
        assert app is not None
        app.installEventFilter(self)

    def _dock(self, w: Any, area: Any, menu: Any) -> Any:
        d = QtWidgets.QDockWidget(w.windowTitle() or "panel", self)
        d.setObjectName(d.windowTitle())
        d.setWidget(w)
        d.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.addDockWidget(area, d)
        menu.addAction(d.toggleViewAction())
        self.docks.append(d)
        return d

    # -- keyboard -------------------------------------------------------------

    def eventFilter(self, obj: Any, ev: Any) -> bool:
        t = ev.type()
        if t == QtCore.QEvent.Type.ApplicationDeactivate:
            self._release_all()
            return False
        if t not in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease):
            return False
        # ONCE per key. Qt passes the same event through the native window, the
        # focused widget and each parent that ignores it, and the application
        # filter sees every hop: handling it twice would give two `nudge` steps.
        # It is handled only at the real target (the focused widget, or the
        # active window without focus), which is also the first widget hop.
        focus = QtWidgets.QApplication.focusWidget()
        if obj is not (focus if focus is not None else QtWidgets.QApplication.activeWindow()):
            return False
        code = int(ev.key())
        pressed = t == QtCore.QEvent.Type.KeyPress
        typing = isinstance(focus, (QtWidgets.QAbstractSpinBox, QtWidgets.QLineEdit))
        if code == int(Qt.Key.Key_Escape):
            if pressed:
                if typing:
                    focus.clearFocus()         # leave the box, not the demo
                else:
                    self.close()
            return True
        if code in self._keymap:
            if ev.isAutoRepeat():
                return True                    # holding is NOT many presses
            j, sign = self._keymap[code]
            (self._press if pressed else self._release)(j, sign)
            return True
        if code in self._digits and typing:
            return False                       # an angle being typed
        if code in self._others or code in self._digits:
            if pressed and not ev.isAutoRepeat():
                self._on_key(code)
            return True
        return False

    def closeEvent(self, ev: Any) -> None:
        self.closed = True
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self._release_all()
        self.view.shutdown()
        super().closeEvent(ev)


def _is_joints(w: Any) -> bool:
    return str(w.windowTitle()).startswith("joint angles")


def _is_contact(w: Any) -> bool:
    return str(w.windowTitle()).startswith("FSR / contact")
