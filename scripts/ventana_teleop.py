"""La ventana unica de las demos de teleop: escena 3D, graficos y panel en UNA ventana.

`demo_teleop.py` y `demo_teleop_real.py` abrian cinco ventanas sueltas: el visor
pasivo de MuJoCo (GLFW), tres de `LivePlots` y el panel de control. Este modulo
las junta en una `QMainWindow`: la escena al centro y los graficos y el panel en
paneles acoplables (`QDockWidget`), que se pueden mover, apilar en pestanas o
sacar a una ventana aparte, y volver a mostrar desde el menu "Ver".

POR QUE LA ESCENA YA NO ES EL VISOR PASIVO. `launch_passive` abre una ventana
GLFW que es de MuJoCo, y Qt no la puede contener. Aca la escena se dibuja fuera
de pantalla con `mujoco.Renderer` y la imagen se pinta en un widget de Qt.
Medido en la maquina A (2026-12-09), con el fantasma incluido: 0.53 ms por cuadro
a 640x480, 1.00 ms a 960x540 y 1.36 ms a 1280x720. A 60 Hz eso es ~8% del cuadro
en el peor caso, asi que la escena se redibuja en cada tick.

Lo que se gana y lo que se pierde frente al visor pasivo:

  - SE GANA LA SUELTA DE TECLAS. `key_callback` del visor solo avisaba la tecla
    apretada, y por eso las teclas quedaban trabadas (o, con el brazo real,
    daban un paso). Qt avisa la suelta, asi que en TODA la ventana la junta se
    mueve mientras se mantiene la tecla y frena al soltarla o al perder el foco
    la ventana -- lo que antes hacia solo el panel.
  - SE GANA QUE NINGUNA TECLA CHOCA CON UN ATAJO. Las 26 letras eran atajos del
    visor (ver el comentario de `KEYMAP` en `demo_teleop.py`); aca no hay visor.
  - SE PIERDE la perturbacion con Ctrl+arrastre y los menus del visor. La camara
    se maneja igual que en el visor de MuJoCo: boton izquierdo gira, derecho
    traslada, rueda o boton del medio acerca, y Shift cambia el eje. Doble clic
    vuelve a la camara inicial.

EL FANTASMA no cambia de mecanismo: `draw_ghost(..., append=True)` lo agrega a la
escena del renderer despues de `update_scene`, igual que antes se dibujaba en
`user_scn`. El contexto de render es el de la PLANTA, como en el visor, asi que
la trampa del `dataid` (2 * `geom_dataid`) sigue resuelta en `erp.viz.ghost`.

TAMANO DEL RENDER. `mujoco.Renderer` no acepta mas que el framebuffer fuera de
pantalla del modelo (`<global offwidth offheight>`, 1280x720 en `scene.xml`). El
render sigue el tamano del widget hasta ese tope, con la misma proporcion; mas
grande, la imagen se escala. Al cambiar el tamano el renderer se rehace, pero
recien cuando el tamano se queda quieto `REHACER_MS`: rehacerlo en cada cuadro de
un arrastre seria caro. Y SE CIERRA el viejo antes de crear el nuevo: un segundo
`Renderer` en el mismo proceso dibuja en negro si el primero sigue abierto
(medido, ver `.claude/skills/goal/references/teleop.md`).

SIN TESTS, como el resto del lazo: necesita pantalla. No pasa por CI (esta en
`scripts/`): correr `ruff` a mano.

Castellano, como los scripts que la usan.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import mujoco as mj
import numpy as np
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt

# Cuanto tiene que quedarse quieto el tamano del widget antes de rehacer el
# renderer, ms. Mientras tanto se escala la imagen vieja.
REHACER_MS = 150

# Sensibilidad de la rueda, la misma que el visor de MuJoCo (simulate.cc:
# `mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05 * scroll, ...)`).
RUEDA_ZOOM = 0.05

# Camara inicial (y la del doble clic): el punto de vista de `overview_cam` del
# XML, (0.5, -0.5, 0.4) m mirando al brazo, pero como camara LIBRE para poder
# girarla. `mjv_defaultFreeCamera` sola queda muy cerca en este modelo: 0.50 m
# sobre `stat.center` (z = 0.047 m) con el brazo de ~0.35 m de alto, y la
# escena muestra la mitad del brazo. Grados y metros, marco mundo.
CAMARA_AZIMUT = 135.0
CAMARA_ELEVACION = -25.0
CAMARA_DISTANCIA = 0.9
CAMARA_ALTURA = 0.15        # z del punto mirado


def camara_inicial(model: Any, cam: Any) -> None:
    """Pone `cam` en la camara inicial de la demo (ver CAMARA_*)."""
    mj.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [float(model.stat.center[0]), float(model.stat.center[1]), CAMARA_ALTURA]
    cam.distance = CAMARA_DISTANCIA
    cam.azimuth = CAMARA_AZIMUT
    cam.elevation = CAMARA_ELEVACION


def _pos(ev: Any) -> tuple[float, float]:
    """Posicion del mouse en pixeles del widget. PyQt5 tiene `pos`, Qt6 `position`."""
    p = ev.position() if hasattr(ev, "position") else ev.pos()
    return float(p.x()), float(p.y())


class Vista3D(QtWidgets.QWidget):
    """La escena de MuJoCo, dibujada fuera de pantalla y pintada como imagen.

    `render(overlay)` dibuja un cuadro: `update_scene` sobre `data` con la camara
    del widget, despues `overlay(scene)` agrega lo que quiera (el fantasma), y la
    imagen se pinta en el proximo `paintEvent`. `textos` se dibuja encima, en las
    esquinas, como antes `viewer.set_texts`.
    """

    def __init__(self, model: Any, data: Any) -> None:
        super().__init__()
        self.model = model
        self.data = data
        self.cam = mj.MjvCamera()
        camara_inicial(model, self.cam)
        self.opt = mj.MjvOption()
        self.textos: dict[str, str] = {}
        self._max = (int(model.vis.global_.offwidth), int(model.vis.global_.offheight))
        self._renderer: Any = None
        self._tam = (0, 0)
        self._rgb: Any = None          # la imagen apunta a este buffer: vivo mientras se pinta
        self._img: Any = None
        self._ultimo: tuple[float, float] | None = None
        self._rehacer = QtCore.QTimer(self)
        self._rehacer.setSingleShot(True)
        self._rehacer.timeout.connect(self._cerrar_renderer)
        self.setMinimumSize(320, 240)
        # Sin foco propio: las teclas las maneja la ventana entera (ver
        # `VentanaTeleop.eventFilter`), y un widget con foco solo las taparia.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._fuente = QtGui.QFont("Consolas", 10)
        self._fuente.setStyleHint(QtGui.QFont.StyleHint.Monospace)

    # -- render ---------------------------------------------------------------

    def _tam_objetivo(self) -> tuple[int, int]:
        """Tamano del widget, recortado al framebuffer con la misma proporcion."""
        w, h = max(1, self.width()), max(1, self.height())
        s = min(1.0, self._max[0] / w, self._max[1] / h)
        return max(1, int(w * s)), max(1, int(h * s))

    def _cerrar_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def render(self, overlay: Callable[[Any], None] | None = None) -> None:
        """Un cuadro. `overlay(scene)` corre despues de `update_scene`."""
        if self._renderer is None:
            self._tam = self._tam_objetivo()
            self._renderer = mj.Renderer(self.model, height=self._tam[1], width=self._tam[0])
        r = self._renderer
        r.update_scene(self.data, self.cam, self.opt)
        if overlay is not None:
            overlay(r.scene)
        self._rgb = np.ascontiguousarray(r.render())
        h, w = self._rgb.shape[:2]
        self._img = QtGui.QImage(self._rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888)
        self.update()

    def resizeEvent(self, ev: Any) -> None:
        # Se rehace recien cuando el tamano se queda quieto; hasta entonces el
        # cuadro viejo se escala.
        if self._renderer is not None and self._tam_objetivo() != self._tam:
            self._rehacer.start(REHACER_MS)
        super().resizeEvent(ev)

    def paintEvent(self, ev: Any) -> None:
        p = QtGui.QPainter(self)
        try:
            if self._img is None:
                p.fillRect(self.rect(), QtGui.QColor(0, 0, 0))
            else:
                p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
                p.drawImage(self.rect(), self._img)
            p.setFont(self._fuente)
            for donde, texto in self.textos.items():
                if texto:
                    self._pintar_texto(p, donde, texto)
        finally:
            p.end()

    def _pintar_texto(self, p: Any, donde: str, texto: str) -> None:
        """Texto en una esquina ('abajo_izq' | 'arriba_der'), sobre un fondo oscuro."""
        margen, borde = 10, 6
        caja = p.fontMetrics().boundingRect(
            QtCore.QRect(0, 0, self.width(), self.height()),
            int(Qt.AlignmentFlag.AlignLeft), texto,
        )
        caja.adjust(-borde, -borde, borde, borde)
        if donde == "arriba_der":
            caja.moveTopRight(QtCore.QPoint(self.width() - margen, margen))
        else:
            caja.moveBottomLeft(QtCore.QPoint(margen, self.height() - margen))
        p.fillRect(caja, QtGui.QColor(0, 0, 0, 150))
        p.setPen(QtGui.QColor(235, 235, 235))
        p.drawText(caja.adjusted(borde, borde, -borde, -borde),
                   int(Qt.AlignmentFlag.AlignLeft), texto)

    # -- camara ---------------------------------------------------------------

    def _mover(self, accion: Any, dx: float, dy: float) -> None:
        """Mueve la camara libre. `dx`, `dy`: desplazamiento del mouse en fracciones
        de la ALTURA del widget, como el visor de MuJoCo.

        mujoco 3.11 le saco el `scn` a `mjv_moveCamera`: la firma es
        `(m, action, reldx, reldy, cam)`. Pasarle la escena, como en 3.x viejo y
        en `simulate.cc`, levanta `TypeError` DENTRO del manejador de Qt: la demo
        sigue corriendo, el error sale solo por consola y la camara no se mueve
        nunca. Asi estuvo hasta 2026-12-14 (maquina A, mujoco 3.11.0).
        """
        mj.mjv_moveCamera(self.model, int(accion), dx, dy, self.cam)
        self.update()

    def mousePressEvent(self, ev: Any) -> None:
        self._ultimo = _pos(ev)

    def mouseReleaseEvent(self, ev: Any) -> None:
        self._ultimo = None

    def mouseMoveEvent(self, ev: Any) -> None:
        if self._ultimo is None:
            return
        x, y = _pos(ev)
        h = max(1.0, float(self.height()))
        dx, dy = (x - self._ultimo[0]) / h, (y - self._ultimo[1]) / h
        self._ultimo = (x, y)
        botones = ev.buttons()
        shift = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        m = mj.mjtMouse
        if botones & Qt.MouseButton.LeftButton:
            accion = m.mjMOUSE_ROTATE_H if shift else m.mjMOUSE_ROTATE_V
        elif botones & Qt.MouseButton.RightButton:
            accion = m.mjMOUSE_MOVE_H if shift else m.mjMOUSE_MOVE_V
        elif botones & Qt.MouseButton.MiddleButton:
            accion = m.mjMOUSE_ZOOM
        else:
            return
        self._mover(accion, dx, dy)

    def wheelEvent(self, ev: Any) -> None:
        pasos = ev.angleDelta().y() / 120.0
        self._mover(mj.mjtMouse.mjMOUSE_ZOOM, 0.0, -RUEDA_ZOOM * pasos)

    def mouseDoubleClickEvent(self, ev: Any) -> None:
        camara_inicial(self.model, self.cam)

    def cerrar(self) -> None:
        self._rehacer.stop()
        self._cerrar_renderer()


class VentanaTeleop(QtWidgets.QMainWindow):
    """La escena al centro; graficos a la derecha y panel abajo, acoplables.

    EL TECLADO ES DE LA VENTANA ENTERA, no de un widget: un filtro de eventos
    sobre la aplicacion toma las teclas de la demo antes que el widget con foco.
    Las de junta (`keymap`) mueven MIENTRAS se mantienen: `presionar` al apretar,
    `soltar` al soltar, y la repeticion automatica se ignora. `otras` van a
    `on_key`. Los digitos ceden a una caja de texto con foco, porque ahi se
    escriben angulos; las letras no, porque en una caja de grados no sirven, y
    una suelta que se tragara la caja dejaria la junta andando.

    Al perder el foco la ventana se llama `soltar_todo`: la suelta de una tecla
    apretada en ese momento le llega a otra aplicacion, nunca a esta.
    """

    def __init__(
        self,
        vista: Vista3D,
        *,
        titulo: str,
        keymap: dict[int, tuple[int, float]],
        otras: Sequence[int],
        digitos: Sequence[int],
        presionar: Callable[[int, float], None],
        soltar: Callable[[int, float], None],
        soltar_todo: Callable[[], None],
        on_key: Callable[[int], None],
        graficos: Sequence[Any] = (),
        panel: Any = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(titulo)
        self.vista = vista
        self.setCentralWidget(vista)
        self._keymap = dict(keymap)
        self._otras = set(otras)
        self._digitos = set(digitos)
        self._presionar = presionar
        self._soltar = soltar
        self._soltar_todo = soltar_todo
        self._on_key = on_key
        self.cerrada = False

        ver = self.menuBar().addMenu("Ver")
        self.docks: list[Any] = []
        area_der = Qt.DockWidgetArea.RightDockWidgetArea
        # Graficos a la derecha: los de cada link apilados en pestanas (cada uno
        # es una grilla de 3 x n_tipos y uno abajo del otro quedarian chatos), y
        # juntas + NIS (y contacto, en pestana con ella) debajo.
        links = [w for w in graficos if not _es_juntas(w) and not _es_contacto(w)]
        resto = [w for w in graficos if _es_juntas(w) or _es_contacto(w)]
        # El orden importa: PRIMERO partir el area en dos (links arriba, resto
        # abajo) y DESPUES apilar en pestanas. Apilando antes, `splitDockWidget`
        # sobre un dock que ya es pestana lo mete en el mismo grupo -- medido:
        # quedaban link1, juntas y link2 como tres pestanas de un solo grupo.
        d_links = [self._dock(w, area_der, ver) for w in links]
        d_resto = [self._dock(w, area_der, ver) for w in resto]
        if d_links and d_resto:
            self.splitDockWidget(d_links[0], d_resto[0], Qt.Orientation.Vertical)
        for grupo in (d_links, d_resto):
            for d in grupo[1:]:
                self.tabifyDockWidget(grupo[0], d)
            if grupo:
                grupo[0].raise_()
        if panel is not None:
            self._dock(panel, Qt.DockWidgetArea.BottomDockWidgetArea, ver)
        if graficos:
            # La escena y los graficos se reparten el ancho a medias.
            self.resizeDocks([d for d in self.docks if d.widget() in graficos][:1],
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

    # -- teclado --------------------------------------------------------------

    def eventFilter(self, obj: Any, ev: Any) -> bool:
        t = ev.type()
        if t == QtCore.QEvent.Type.ApplicationDeactivate:
            self._soltar_todo()
            return False
        if t not in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease):
            return False
        # UNA vez por tecla. Qt pasa el mismo evento por la ventana nativa, por
        # el widget con foco y por cada padre que lo ignora, y el filtro de la
        # aplicacion lo ve en cada escala: manejarlo dos veces daria dos pasos
        # con `nudge`. Se maneja solo en el destino real -- el widget con foco,
        # o la ventana activa si no hay foco --, que es tambien la primera
        # escala de widget, asi que un evento consumido ahi no sigue de largo.
        # Toda ventana de esta aplicacion es de la demo (los paneles flotantes
        # incluidos), asi que no hace falta preguntar de quien es el widget.
        foco = QtWidgets.QApplication.focusWidget()
        if obj is not (foco if foco is not None else QtWidgets.QApplication.activeWindow()):
            return False
        code = int(ev.key())
        presion = t == QtCore.QEvent.Type.KeyPress
        texto = isinstance(foco, (QtWidgets.QAbstractSpinBox, QtWidgets.QLineEdit))
        if code == int(Qt.Key.Key_Escape):
            if presion:
                if texto:
                    foco.clearFocus()          # salir de la caja, no de la demo
                else:
                    self.close()
            return True
        if code in self._keymap:
            if ev.isAutoRepeat():
                return True                    # mantener NO son muchas pulsaciones
            j, signo = self._keymap[code]
            (self._presionar if presion else self._soltar)(j, signo)
            return True
        if code in self._digitos and texto:
            return False                       # un angulo que se esta escribiendo
        if code in self._otras or code in self._digitos:
            if presion and not ev.isAutoRepeat():
                self._on_key(code)
            return True
        return False

    def closeEvent(self, ev: Any) -> None:
        self.cerrada = True
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self._soltar_todo()
        self.vista.cerrar()
        super().closeEvent(ev)


def _es_juntas(w: Any) -> bool:
    return str(w.windowTitle()).startswith("joint angles")


def _es_contacto(w: Any) -> bool:
    return str(w.windowTitle()).startswith("FSR / contact")
