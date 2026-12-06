"""Orquestador principal del experimento.

Se encarga de:

- Leer la configuración de ``start_time`` por video desde ``config.txt``.
- Procesar uno o varios videos de una carpeta.
- Coordinar tracker, lógica de eventos y visualización.
- Delegar el resumen y guardado de resultados al objeto ``Labyrinth``.
"""

import os
import cv2
import numpy as np
from tracker import MouseTracker
from logic import EventLogic
from visualizer import ExperimentVisualizer


def load_config(folder: str) -> dict:
	"""Lee el archivo ``config.txt`` de la carpeta si existe.

	Formato esperado (una línea por video, sin extensión)::

		nombre_video = start_time

	Args:
		folder: Ruta a la carpeta donde buscar el ``config.txt``.

	Returns:
		Diccionario ``{nombre_video: start_time}`` con los tiempos de inicio
		personalizados, o ``{}`` si el archivo no existe.
	"""
	config = {}
	config_path = os.path.join(folder, "config.txt")
	if not os.path.exists(config_path):
		print("No se encontro config.txt - usando start_time del input para todos los videos.")
		return config
	with open(config_path, encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line or "=" not in line:
				continue
			name, value = line.split("=", 1)
			config[name.strip()] = float(value.strip())
	print(f"Config cargado: {len(config)} videos con start_time personalizado.")
	return config


def process_single_video(video_path: str, labyrinth, show: bool = True) -> tuple:
	"""Procesa un unico video y retorna los eventos registrados.

	Args:
		video_path: Ruta al archivo de video.
		labyrinth: Objeto ``Labyrinth`` con los parametros del experimento.
		show: Si es True abre las ventanas ``frame`` y ``fgmask`` mientras
			procesa. Con False corre sin interfaz (mas rapido).

	Returns:
		Tupla ``(events, trajectory_x, trajectory_y, trajectory_breaks,
		trajectory_time, first_frame, recording_duration)`` donde:

		- ``events``: dict ``{region_id: ZoneState}`` con los estados de cada
		  region al finalizar el video, o None si no se pudo leer el video.
		- ``trajectory_x``: lista de coordenadas x de la trayectoria.
		- ``trajectory_y``: lista de coordenadas y de la trayectoria.
		- ``trajectory_breaks``: indices de la trayectoria donde empieza un
		  tramo nuevo tras readquirir al raton lejos del ultimo punto.
		- ``trajectory_time``: timestamp en segundos de cada punto.
		- ``first_frame``: primer frame del video como np.ndarray para generar
		  la imagen de trayectoria, o None si no se pudo leer.
		- ``recording_duration``: segundos grabados (sin el calentamiento).
	"""
	failure = (None, [], [], [], [], None, 0.0)

	# Reiniciar trayectoria para este video
	labyrinth.trajectory_x      = []
	labyrinth.trajectory_y      = []
	labyrinth.trajectory_time   = []
	labyrinth.trajectory_breaks = []

	# --- Abrir video ---
	cap = cv2.VideoCapture(video_path)
	if not cap.isOpened():
		print(f"No se pudo abrir el video {video_path}")
		return failure
	fps = float(cap.get(cv2.CAP_PROP_FPS))
	if fps <= 0:
		print(f"El video {video_path} reporta un FPS invalido")
		cap.release()
		return failure
	print(f"FPS: {fps}")
	width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
	height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
	labyrinth.fps = fps

	try:
		# Guardar primer frame antes del loop para imagen de trayectoria
		ret, first_frame = cap.read()
		if not ret:
			print(f"No se pudo leer el primer frame de {video_path}")
			return failure
		cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rebobinar al inicio

		# Construir mascara del area valida del laberinto a partir de las regiones.
		# Restringe la deteccion a la zona del laberinto y descarta artefactos de borde.
		valid_mask = labyrinth.get_valid_mask(height, width)

		tracker = MouseTracker(**labyrinth.tracker_kwargs())
		tracker.set_valid_mask(valid_mask)
		logic      = labyrinth.build_logic()
		visualizer = ExperimentVisualizer(labyrinth.regions, hitbox_size=labyrinth.hitbox_size)

		start_frame = max(1, int(labyrinth.start_time * fps))
		end_frame   = int(labyrinth.end_time * fps) if labyrinth.end_time else None

		if show:
			cv2.namedWindow("frame", cv2.WINDOW_NORMAL)
			cv2.resizeWindow("frame", width, height)
			cv2.namedWindow("fgmask", cv2.WINDOW_NORMAL)
			cv2.resizeWindow("fgmask", width, height)

		frame_idx = 0
		t = 0.0

		# --- Loop principal ---
		while True:
			ret, frame = cap.read()
			if not ret:
				break

			frame_idx += 1
			if end_frame is not None and frame_idx > end_frame:
				frame_idx -= 1
				break
			t = frame_idx / fps

			gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

			if frame_idx == start_frame:
				tracker.start_recording()

			pos_real, fgmask = tracker.locate(gray)

			if frame_idx >= start_frame:
				logic.update(pos_real, t, frame_idx)

			labyrinth.process_frame(position=pos_real, time=t)

			if show:
				fgmask = visualizer.draw_trajectory_on_mask(
					fgmask,
					tracker.trajectory,
					frame_idx,
					start_frame,
					trajectory_breaks=tracker.trajectory_breaks,
				)
				visualizer.draw_regions(frame, logic.states)
				visualizer.draw_hitbox(frame, pos_real, logic.states)

				cv2.putText(frame, os.path.basename(video_path), (10, 20),
							cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
				cv2.putText(frame, f"t = {t:.2f} s", (10, 40),
							cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

				cv2.imshow("frame", frame)
				cv2.imshow("fgmask", fgmask)

				if cv2.waitKey(1) & 0xFF == 27:
					break

		# Cerrar los eventos que sigan abiertos al terminar el video
		logic.finalize(t, frame_idx)
	finally:
		cap.release()
		if show:
			cv2.destroyAllWindows()

	# Duracion real grabada: tiempo total procesado menos el warmup inicial.
	recording_duration = max(0.0, (frame_idx / fps) - labyrinth.start_time)

	return (
		logic.states,
		list(labyrinth.trajectory_x),
		list(labyrinth.trajectory_y),
		list(tracker.trajectory_breaks),
		list(labyrinth.trajectory_time),
		first_frame,
		recording_duration,
	)


def main(labyrinth, show: bool = True) -> None:
	"""Procesa uno o varios videos según si ``video_path`` es un archivo o carpeta.

	Si existe un ``config.txt`` en la carpeta, usa el ``start_time`` definido
	por video. Si no, usa el ``start_time`` del input como valor por defecto
	para todos los videos. Al finalizar llama a ``labyrinth.process_video()``
	con los resultados acumulados de todos los videos.

	Args:
		labyrinth: Objeto ``Labyrinth`` con los parámetros del experimento.
		show: Si es False procesa sin abrir ventanas.
	"""
	extensions = ('.mp4', '.avi', '.mov', '.mkv')
	video_path = labyrinth.video_path

	# --- Determinar lista de videos a procesar ---
	if os.path.isdir(video_path):
		folder = video_path
		videos = sorted([
			os.path.join(folder, f)
			for f in os.listdir(folder)
			if f.lower().endswith(extensions)
		])
		if not videos:
			print(f"No se encontraron videos en {folder}")
			return
	else:
		folder = os.path.dirname(video_path)
		videos = [video_path]

	config = load_config(folder)
	default_start_time = labyrinth.start_time

	all_results             = {}
	all_trajectories        = {}
	all_video_paths         = {}
	all_first_frames        = {}
	all_start_times         = {}
	all_recording_durations = {}

	for video_file in videos:
		video_name = os.path.splitext(os.path.basename(video_file))[0]
		labyrinth.start_time = config.get(video_name, default_start_time)
		print(f"\nProcesando: {video_name} (start_time={labyrinth.start_time}s)")

		(events, traj_x, traj_y, traj_breaks, traj_time,
		 first_frame, recording_duration) = process_single_video(video_file, labyrinth, show=show)

		if events is None:
			print(f"[ADVERTENCIA] Se omite {video_name}: no se pudo leer el video.")
			continue

		all_results[video_name]             = events
		all_trajectories[video_name]        = (traj_x, traj_y, traj_breaks, traj_time)
		all_video_paths[video_name]         = video_file
		all_first_frames[video_name]        = first_frame
		all_start_times[video_name]         = labyrinth.start_time
		all_recording_durations[video_name] = recording_duration

	if not all_results:
		print("No se proceso ningun video: no hay resultados que guardar.")
		return

	labyrinth.process_video(
		all_results=all_results,
		all_trajectories=all_trajectories,
		all_video_paths=all_video_paths,
		all_first_frames=all_first_frames,
		all_start_times=all_start_times,
		all_recording_durations=all_recording_durations,
	)