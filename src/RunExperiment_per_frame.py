"""RunExperiment_per_frame.py
===========================

Motor de análisis frame a frame controlado externamente.

El analizador no avanza por su cuenta — procesa exactamente un frame
por cada llamada a ``next()``, y queda suspendido entre llamadas.
No se gasta ningún recurso si no se solicita avance.

Los frames ya procesados se almacenan en un cache interno indexado,
lo que permite a la GUI acceder a cualquier frame anterior sin
reanalizar nada.

Componentes
-----------
FrameData
    Resultado de procesar un frame: imagen renderizada + datos de análisis.
VideoAnalyzer
    Procesa un frame por llamada a ``next()``. Mantiene cache de todos
    los frames procesados. No corre en segundo plano.

Uso típico::

    from RunExperiment_per_frame import VideoAnalyzer

    analyzer = VideoAnalyzer(labyrinth, video_path="../videos/CrossMaze/video1.mov")

    # Avanzar un frame (analiza y devuelve)
    frame_data = analyzer.next()

    # Avanzar varios frames
    for _ in range(10):
        frame_data = analyzer.next()

    # Acceder a un frame ya analizado sin reanalizar
    frame_data = analyzer.get(0)   # primer frame
    frame_data = analyzer.get(-1)  # último frame procesado hasta ahora
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, replace

import cv2
import numpy as np

from tracker import MouseTracker
from visualizer import ExperimentVisualizer
from RunExperiment import load_config


# ---------------------------------------------------------------------------
# Estructura de datos
# ---------------------------------------------------------------------------

@dataclass
class FrameData:
    """Resultado del análisis de un único frame.

    Attributes:
        index: Índice absoluto del frame dentro del video (empieza en 1, igual que RunExperiment).
        time: Tiempo en segundos correspondiente al frame.
        image: Frame renderizado en BGR con regiones, hitbox y trayectoria
            dibujadas. Listo para mostrar en la GUI.
        position: Posición detectada del sujeto como ``(x, y)``, o ``None``
            si no se detectó o si el frame es anterior a ``start_time``.
        region_states: Snapshot del diccionario ``{region_id: ZoneState}``
            con el estado de cada región en este frame exacto.
        recording_active: ``True`` si el frame pertenece al período de
            grabación (posterior a ``start_time``).
        trajectory_len: Cantidad de puntos de la trayectoria hasta este frame.
            Permite redibujar la trayectoria sin guardar una copia por frame.
    """
    index:            int
    time:             float
    image:            np.ndarray | None
    position:         tuple[int, int] | None
    region_states:    dict
    recording_active: bool
    trajectory_len:   int = 0


# ---------------------------------------------------------------------------
# Analizador
# ---------------------------------------------------------------------------

class VideoAnalyzer:
    """Analizador de video controlado externamente, frame a frame.

    Procesa exactamente un frame por llamada a ``next()``. Entre llamadas
    no consume CPU ni memoria adicional. El estado del tracker MOG se
    preserva correctamente porque el análisis siempre es secuencial.

    Los frames procesados se acumulan en un cache interno (``_cache``)
    accesible por índice mediante ``get()``. Para no agotar la memoria solo
    los últimos ``image_cache_size`` frames conservan su imagen; de los
    anteriores se guardan únicamente los datos, y ``get()`` vuelve a
    renderizar la imagen leyendo el frame del video cuando hace falta.

    Attributes:
        total_frames: Número total de frames del video. Disponible tras
            la inicialización.
        fps: FPS del video. Disponible tras la inicialización.
        processed_count: Número de frames procesados hasta el momento.

    Args:
        labyrinth: Objeto ``Labyrinth`` con todos los parámetros del
            experimento.
        video_path: Ruta del video a analizar. Si es None se usa
            ``labyrinth.video_path``, que debe ser un archivo (no una carpeta).
        image_cache_size: Cantidad de frames recientes que conservan su imagen.

    Raises:
        RuntimeError: Si el video no se puede abrir o la ruta es una carpeta.

    Example::

        analyzer = VideoAnalyzer(labyrinth)

        while not analyzer.is_done():
            frame_data = analyzer.next()
            gui.display(frame_data.image)
            if user_paused:
                break  # el analizador queda suspendido aquí
    """

    def __init__(self, labyrinth, video_path: str | None = None,
                 image_cache_size: int = 60):
        """Inicializa el analizador y abre el video.

        Abre la captura de video y construye el tracker, la lógica de
        eventos y el visualizador. No procesa ningún frame todavía.

        Args:
            labyrinth: Objeto ``Labyrinth`` configurado.
            video_path: Ruta del video. Si es None usa ``labyrinth.video_path``.
            image_cache_size: Frames recientes que conservan su imagen.

        Raises:
            RuntimeError: Si el video no se puede abrir.
        """
        self._labyrinth = labyrinth

        path = video_path or labyrinth.video_path
        if os.path.isdir(path):
            raise RuntimeError(
                f"{path} es una carpeta: indica el archivo de video con video_path=..."
            )
        self._video_path = path

        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el video: {path}")

        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if self.fps <= 0:
            self._cap.release()
            raise RuntimeError(f"El video reporta un FPS invalido: {path}")
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width             = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height            = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        labyrinth.fps     = self.fps

        # start_time por video desde config.txt, igual que RunExperiment.main
        folder = os.path.dirname(path)
        name = os.path.splitext(os.path.basename(path))[0]
        labyrinth.start_time = load_config(folder).get(name, labyrinth.start_time)

        self._start_frame = max(1, int(labyrinth.start_time * self.fps))
        self._end_frame   = int(labyrinth.end_time * self.fps) if labyrinth.end_time else None
        self._frame_idx   = 0
        self._done        = False
        self._image_cache_size = image_cache_size
        self._cache: list[FrameData] = []
        self._reader = None   # segundo VideoCapture, solo para re-renderizar

        labyrinth.trajectory_x      = []
        labyrinth.trajectory_y      = []
        labyrinth.trajectory_time   = []
        labyrinth.trajectory_breaks = []

        valid_mask = labyrinth.get_valid_mask(height, width)

        self._tracker = MouseTracker(**labyrinth.tracker_kwargs())
        self._tracker.set_valid_mask(valid_mask)

        self._logic = labyrinth.build_logic()
        self._visualizer = ExperimentVisualizer(labyrinth.regions,
                                                hitbox_size=labyrinth.hitbox_size)

    # ------------------------------------------------------------------
    # Interfaz pública
    # ------------------------------------------------------------------

    @property
    def processed_count(self) -> int:
        """Número de frames procesados hasta el momento.

        Returns:
            Entero >= 0.
        """
        return len(self._cache)

    def is_done(self) -> bool:
        """Indica si el video fue procesado en su totalidad.

        Returns:
            ``True`` cuando no quedan más frames por analizar.
        """
        return self._done

    @property
    def states(self) -> dict:
        """Estado vivo de las regiones ``{region_id: ZoneState}``."""
        return self._logic.states

    @property
    def trajectory_breaks(self) -> list:
        """Índices de la trayectoria donde empieza un tramo nuevo."""
        return self._tracker.trajectory_breaks

    def next(self) -> FrameData | None:
        """Procesa el siguiente frame y lo devuelve.

        Avanza exactamente un frame en el video. Si el video ya fue
        procesado completamente, devuelve ``None`` sin hacer nada. Al llegar
        al final (o a ``end_time``) cierra los eventos abiertos.

        Returns:
            El ``FrameData`` del frame recién procesado, o ``None`` si
            el video ya terminó.
        """
        if self._done:
            return None

        ret, frame = self._cap.read()
        if not ret or (self._end_frame is not None and self._frame_idx + 1 > self._end_frame):
            self._finish()
            return None

        frame_data = self._process_frame(frame)
        self._cache.append(frame_data)
        self._frame_idx += 1

        # Soltar la imagen de los frames viejos (se re-renderiza bajo demanda)
        old = len(self._cache) - 1 - self._image_cache_size
        if old >= 0:
            self._cache[old].image = None
        return frame_data

    def get(self, index: int) -> FrameData | None:
        """Devuelve un frame ya procesado del cache por índice.

        No analiza nada. Si el frame ya no conserva su imagen, la
        re-renderiza leyendo el frame del video. Acepta índices negativos
        (``-1`` = último procesado hasta ahora).

        Args:
            index: Índice del frame. Negativo cuenta desde el último
                disponible.

        Returns:
            El ``FrameData`` correspondiente, o ``None`` si el índice
            está fuera del rango de frames ya procesados.
        """
        if not self._cache:
            return None
        try:
            fd = self._cache[index]
        except IndexError:
            return None
        if fd.image is not None:
            return fd
        return replace(fd, image=self._rerender(fd))

    def release(self) -> None:
        """Libera los recursos de video explícitamente.

        Útil si se quiere interrumpir el análisis antes de que el video
        finalice. Cierra también los eventos que estén abiertos.
        """
        if not self._done:
            self._finish()
        if self._reader is not None:
            self._reader.release()
            self._reader = None

    def _finish(self) -> None:
        """Marca el análisis como terminado y cierra los eventos abiertos."""
        if self._done:
            return
        self._done = True
        self._cap.release()
        if self._cache:
            last = self._cache[-1]
            self._logic.finalize(last.time, last.index)

    # ------------------------------------------------------------------
    # Procesamiento interno
    # ------------------------------------------------------------------

    def _process_frame(self, frame: np.ndarray) -> FrameData:
        """Procesa un frame crudo y produce un FrameData.

        Aplica el tracker, actualiza la lógica de eventos y renderiza
        las anotaciones sobre el frame.

        Args:
            frame: Frame BGR crudo leído del video.

        Returns:
            FrameData con imagen renderizada y snapshot del estado.
        """
        idx              = self._frame_idx + 1   # convención 1-based, igual que RunExperiment
        t                = idx / self.fps
        recording_active = idx >= self._start_frame

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if idx == self._start_frame:
            self._tracker.start_recording()

        pos_real, _ = self._tracker.locate(gray)

        if recording_active:
            self._logic.update(pos_real, t, idx)
            self._labyrinth.process_frame(position=pos_real, time=t)

        position = pos_real if recording_active else None
        states = copy.deepcopy(self._logic.states)
        traj_len = len(self._tracker.trajectory)

        rendered = self._render(frame, idx, t, position, states, traj_len)

        return FrameData(
            index=idx,
            time=t,
            image=rendered,
            position=position,
            region_states=states,
            recording_active=recording_active,
            trajectory_len=traj_len,
        )

    def _render(self, frame: np.ndarray, idx: int, t: float, position,
                states: dict, traj_len: int) -> np.ndarray:
        """Dibuja regiones, hitbox, trayectoria y texto sobre una copia del frame.

        Args:
            frame: Frame BGR crudo.
            idx: Índice 1-based del frame.
            t: Tiempo en segundos.
            position: Posición ``(x, y)`` o None.
            states: Snapshot ``{region_id: ZoneState}`` de ese frame.
            traj_len: Puntos de la trayectoria a dibujar.

        Returns:
            Imagen BGR anotada.
        """
        rendered = frame.copy()
        self._visualizer.draw_regions(rendered, states)
        self._visualizer.draw_hitbox(rendered, position, states)

        traj = self._tracker.trajectory[:traj_len]
        breaks = set(self._tracker.trajectory_breaks)
        for i in range(1, len(traj)):
            if i in breaks:
                continue
            cv2.line(rendered, traj[i - 1], traj[i], (255, 0, 255), 2)

        cv2.putText(rendered, f"Frame {idx}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(rendered, f"t = {t:.2f} s", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return rendered

    def _rerender(self, fd: FrameData) -> np.ndarray | None:
        """Vuelve a generar la imagen de un frame ya procesado.

        Lee el frame crudo con un segundo ``VideoCapture`` (para no mover la
        lectura principal) y lo anota con los datos guardados.

        Args:
            fd: ``FrameData`` sin imagen.

        Returns:
            Imagen BGR anotada, o None si no se pudo leer el frame.
        """
        if self._reader is None:
            self._reader = cv2.VideoCapture(self._video_path)
        self._reader.set(cv2.CAP_PROP_POS_FRAMES, fd.index - 1)
        ret, frame = self._reader.read()
        if not ret:
            return None
        return self._render(frame, fd.index, fd.time, fd.position,
                            fd.region_states, fd.trajectory_len)