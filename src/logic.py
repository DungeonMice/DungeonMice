"""Logica de eventos de entrada y salida en regiones de interes.

Este modulo es independiente de OpenCV y de cualquier interfaz grafica.
Recibe posiciones y tiempos, y mantiene el historial de cada region.
"""

import math


class ZoneState:
	"""Estado temporal asociado a una region de interes.

	Attributes:
		inside: True si el objeto esta actualmente dentro de la region.
		enter_time: Timestamp en segundos del ultimo ingreso, o None si
			el objeto no esta dentro.
		enter_frame: Lista de frames absolutos en los que ocurrio una entrada.
		exit_frame: Lista de frames absolutos en los que ocurrio una salida.
		total_time: Tiempo total acumulado en segundos dentro de la region.
		entries: Numero total de entradas a la region.
		events: Lista de tuplas (enter_time, exit_time) en segundos.
		_last_position: Ultima posicion registrada dentro de la region.
		_current_distance: Distancia acumulada en pixeles durante el evento actual.
	"""

	def __init__(self):
		"""Inicializa el estado de una region con todos los contadores en cero."""
		self.inside: bool = False
		self.enter_time: float | None = None
		self.enter_frame: list[int] = []
		self.exit_frame: list[int] = []
		self.total_time: float = 0.0
		self.entries: int = 0
		self.events: list[tuple[float, float]] = []
		self._last_position: tuple | None = None
		self._current_distance: float = 0.0


class EventLogic:
	"""Logica de eventos de entrada y salida para multiples regiones.

	Recibe posiciones del objeto a lo largo del tiempo y determina
	eventos de entrada y salida en cada region de interes.

	Un evento se descarta al salir si su duracion es menor a ``min_entry_time``
	O si la distancia acumulada dentro de la region es menor a
	``min_entry_distance``. El primer criterio filtra roces de borde y el
	segundo filtra artefactos del tracker (deteccion quieta sin movimiento real).

	Si el tracker pierde al objeto por mas de ``max_gap`` segundos, los eventos
	abiertos se cierran en el ultimo instante en que se vio al objeto. Asi el
	tiempo perdido no se acredita a la region y una readquisicion lejana no
	genera una duracion enorme.

	Al terminar el video hay que llamar a ``finalize`` para cerrar los eventos
	que sigan abiertos (por ejemplo, el raton termina dentro de un brazo).

	Attributes:
		regions: Lista de regiones de interes.
		hitbox_w: Semiancho de la hitbox cuadrada en pixeles.
		hitbox_h: Semialto de la hitbox cuadrada en pixeles.
		min_entry_time: Duracion minima (s) para que una entrada se cuente.
		min_entry_distance: Distancia minima (px) recorrida dentro de la
			region para que una entrada se cuente.
		max_gap: Segundos sin posicion a partir de los cuales se cierran los
			eventos abiertos.
		states: Diccionario {region_id: ZoneState} con el estado de cada region.
	"""

	def __init__(
		self,
		region_manager,
		hitbox_size: int = 0,
		min_entry_time: float = 0.5,
		min_entry_distance: float = 10.0,
		max_gap: float = 1.0,
	):
		"""Inicializa la logica de eventos.

		Args:
			region_manager: Objeto RegionManager con la lista de regiones.
			hitbox_size: Semilado de la hitbox cuadrada en pixeles.
			min_entry_time: Duracion minima en segundos para que una entrada se
				cuente. Roces de borde (< 0.5 s) quedan descartados. Default 0.5.
			min_entry_distance: Distancia minima en pixeles dentro de la region
				para que una entrada se cuente. Default 10.0.
			max_gap: Segundos sin posicion para dar por interrumpido el evento
				abierto. Default 1.0.
		"""
		self.regions = region_manager.regions
		self.hitbox_w = hitbox_size
		self.hitbox_h = hitbox_size
		self.min_entry_time = min_entry_time
		self.min_entry_distance = min_entry_distance
		self.max_gap = max_gap
		self.states = {r.region_id: ZoneState() for r in self.regions}
		self._last_seen_t: float | None = None
		self._last_seen_frame: int | None = None

	def _close_event(self, state: ZoneState, t: float, frame_idx: int) -> None:
		"""Cierra el evento abierto de una region aplicando los filtros.

		Si el evento es demasiado corto o con movimiento insignificante se
		descarta (se revierte la entrada). Si no, se acumula el tiempo.

		Args:
			state: Estado de la region cuyo evento se cierra.
			t: Instante de salida en segundos.
			frame_idx: Frame de salida.
		"""
		state.inside = False
		state._last_position = None

		duration = t - state.enter_time  # type: ignore

		if duration < self.min_entry_time or state._current_distance < self.min_entry_distance:
			state.enter_frame.pop()
			state.entries -= 1
			state.enter_time = None
			state._current_distance = 0.0
			return

		state.total_time += duration
		state.exit_frame.append(frame_idx)
		state.events.append((state.enter_time, t))  # type: ignore
		state.enter_time = None
		state._current_distance = 0.0

	def update(self, position, t: float, frame_idx: int) -> None:
		"""Actualiza el estado de todas las regiones dado un nuevo frame.

		Args:
			position: Posicion (x, y) del objeto detectado. Si es None,
				no se actualiza ningun estado.
			t: Timestamp actual en segundos (frame_idx / fps).
			frame_idx: Indice del frame actual, para registro de eventos.
		"""
		if position is None:
			return

		# Si hubo una perdida larga, cerrar los eventos abiertos en el ultimo
		# instante visto antes de procesar la nueva posicion.
		if self._last_seen_t is not None and (t - self._last_seen_t) > self.max_gap:
			for state in self.states.values():
				if state.inside:
					self._close_event(state, self._last_seen_t, self._last_seen_frame)  # type: ignore
		self._last_seen_t = t
		self._last_seen_frame = frame_idx

		for region in self.regions:
			state = self.states[region.region_id]
			# Pasar el estado actual para activar histeresis: si ya esta dentro
			# se usa exit_threshold (< overlap_threshold), evitando micro-salidas
			# cuando la hitbox oscila en el borde de la region.
			inside_now = region.contains_hitbox(
				position, self.hitbox_w, self.hitbox_h,
				currently_inside=state.inside,
			)

			# Evento de entrada
			if inside_now and not state.inside:
				state.inside = True
				state.enter_time = t
				state.enter_frame.append(frame_idx)
				state.entries += 1
				state._last_position = position
				state._current_distance = 0.0

			# Acumular distancia mientras el raton esta dentro
			elif inside_now and state.inside:
				if state._last_position is not None:
					dx = position[0] - state._last_position[0]
					dy = position[1] - state._last_position[1]
					state._current_distance += math.sqrt(dx * dx + dy * dy)
				state._last_position = position

			# Evento de salida
			elif not inside_now and state.inside:
				self._close_event(state, t, frame_idx)

	def finalize(self, t: float, frame_idx: int) -> None:
		"""Cierra los eventos que sigan abiertos al terminar el video.

		Si el objeto se perdio al final (mas de ``max_gap`` segundos sin
		posicion) el evento se cierra en el ultimo instante visto. Si no, se
		cierra en ``(t, frame_idx)``. Es seguro llamarla mas de una vez.

		Args:
			t: Tiempo del ultimo frame procesado, en segundos.
			frame_idx: Indice del ultimo frame procesado.
		"""
		if self._last_seen_t is None:
			return
		if (t - self._last_seen_t) > self.max_gap:
			end_t, end_frame = self._last_seen_t, self._last_seen_frame
		else:
			end_t, end_frame = t, frame_idx
		for state in self.states.values():
			if state.inside:
				self._close_event(state, end_t, end_frame)  # type: ignore