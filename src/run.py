import os
import sys
from input_loader import load_experiment
from RunExperiment import main

# Cambia aqui el JSON que quieres probar (igual que antes con input1 / input2)
#CONFIG_POR_DEFECTO = "CrossMaze_control_s1.json"
CONFIG_POR_DEFECTO = "MorrisPool_escopolamina_s1.json"
# CONFIG_POR_DEFECTO = "BarnesMaze_control_s1.json"

if __name__ == "__main__":
	args = [a for a in sys.argv[1:] if a != "--sin-ventanas"]
	show = "--sin-ventanas" not in sys.argv[1:]

	if len(args) > 1:
		print("Uso: python run.py [ruta/al/config.json] [--sin-ventanas]")
		sys.exit(1)

	json_path = args[0] if args else CONFIG_POR_DEFECTO

	try:
		labyrinth = load_experiment(json_path)
	except (FileNotFoundError, ValueError) as e:
		print(f"[ERROR] {e}")
		sys.exit(1)

	main(labyrinth, show=show)