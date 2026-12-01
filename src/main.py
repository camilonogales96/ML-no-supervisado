"""Punto de entrada principal del proyecto DBSCAN de síntesis de pedidos.

Uso:
    python src/main.py            -> Entrena si falta el modelo y abre la interfaz web
    python src/main.py --train    -> Fuerza reentrenamiento desde CLI antes de abrir la web
    python src/main.py --port 8050 --no-browser
"""

import argparse
import os
import sys

CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))
RAIZ_PROYECTO = os.path.dirname(CARPETA_SRC)
if RAIZ_PROYECTO not in sys.path:
    sys.path.insert(0, RAIZ_PROYECTO)

from src.train_dbscan import entrenar_desde_cli
from src.web_ui import MODEL_PATH, launch_web_ui


def main() -> None:
    parser = argparse.ArgumentParser(description="Síntesis de pedidos de restaurante con DBSCAN.")
    parser.add_argument("--host", default="127.0.0.1", help="Host del servidor web.")
    parser.add_argument("--port", type=int, default=8000, help="Puerto del servidor web.")
    parser.add_argument("--train", action="store_true", help="Fuerza entrenamiento previo.")
    parser.add_argument("--no-browser", action="store_true", help="No abrir navegador automáticamente.")
    args = parser.parse_args()

    if args.train or not os.path.exists(MODEL_PATH):
        entrenar_desde_cli()

    launch_web_ui(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
