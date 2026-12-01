"""Script CLI de entrenamiento del modelo DBSCAN usando data/dataset/*.json.

Entrena de forma 100% no supervisada extrayendo únicamente el campo ``texto``
de ``data/dataset/train.json`` y ``data/dataset/val.json`` (ignorando todas
las etiquetas de intención y BIO).
"""

import argparse
import json
import os
import sys
from typing import Dict, List

CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))
RAIZ_PROYECTO = os.path.dirname(CARPETA_SRC)
if RAIZ_PROYECTO not in sys.path:
    sys.path.insert(0, RAIZ_PROYECTO)

from src.dbscan_model import SintetizadorPedidosDBSCAN


def cargar_textos_sin_etiquetas(carpeta_dataset: str) -> List[Dict[str, str]]:
    """Carga únicamente el texto de train.json y val.json (sin etiquetas)."""
    mensajes: List[Dict[str, str]] = []
    for nombre in ("train.json", "val.json"):
        ruta = os.path.join(carpeta_dataset, nombre)
        if not os.path.exists(ruta):
            continue
        with open(ruta, "r", encoding="utf-8") as f:
            registros = json.load(f)
        for reg in registros:
            txt = str(reg.get("texto", "")).strip()
            if txt:
                mensajes.append({"texto": txt})
    if not mensajes:
        raise FileNotFoundError(
            f"No se encontraron textos en {carpeta_dataset} (train.json / val.json)."
        )
    return mensajes


def entrenar_desde_cli(
    eps: float = 0.42,
    min_samples: int = 6,
    max_features: int = 1000,
    ngram_max: int = 2,
) -> dict:
    ruta_ontologia = os.path.join(RAIZ_PROYECTO, "data", "menu_ontology.json")
    carpeta_dataset = os.path.join(RAIZ_PROYECTO, "data", "dataset")
    ruta_modelo = os.path.join(RAIZ_PROYECTO, "models", "dbscan_modelo.joblib")
    ruta_metricas = os.path.join(RAIZ_PROYECTO, "models", "dbscan_metrics.json")
    ruta_png = os.path.join(RAIZ_PROYECTO, "reports", "graficas_dbscan.png")

    print("[1/4] Cargando textos sin etiquetas desde data/dataset/train.json + val.json...")
    mensajes = cargar_textos_sin_etiquetas(carpeta_dataset)

    with open(ruta_ontologia, "r", encoding="utf-8") as f:
        ontologia = json.load(f)

    print(f"[2/4] Entrenando DBSCAN con {len(mensajes)} mensajes (eps={eps}, min_samples={min_samples}, metric='cosine')...")
    modelo = SintetizadorPedidosDBSCAN(
        ontologia=ontologia,
        eps=eps,
        min_samples=min_samples,
        max_features=max_features,
        ngram_max=ngram_max,
    )
    metricas = modelo.entrenar(mensajes)
    metricas["dataset_source"] = "data/dataset/train.json + val.json (solo texto, sin etiquetas)"

    print("[3/4] Guardando modelo y métricas...")
    modelo.guardar(ruta_modelo, ruta_metricas)

    print("[4/4] Generando gráficas PNG en reports/graficas_dbscan.png...")
    modelo.generar_graficas_png(ruta_png)

    print("\n=== RESUMEN DBSCAN ===")
    print(f"Fuente del dataset    : {metricas['dataset_source']}")
    print(f"Mensajes procesados   : {metricas['corpus_messages']}")
    print(f"Cláusulas segmentadas : {metricas['total_clauses']}")
    print(f"Clústeres descubiertos: {metricas['n_clusters']} (Producto: {metricas['n_product_clusters']} | Cortesía: {metricas['n_courtesy_clusters']})")
    print(f"Puntos Core / Borde   : {metricas['core_points']} / {metricas['border_points']}")
    print(f"Puntos Ruido (-1)     : {metricas['noise_points']} ({metricas['noise_pct']}%)")
    print(f"Silhouette Score      : {metricas['silhouette_score']}")
    print(f"Davies-Bouldin Index  : {metricas['davies_bouldin_index']}")
    print(f"Calinski-Harabasz     : {metricas['calinski_harabasz_index']}")
    print(f"Reducción de lectura  : {metricas['avg_text_reduction_pct']}%")
    return metricas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena el sintetizador de pedidos con DBSCAN.")
    parser.add_argument("--eps", type=float, default=0.42, help="Radio de vecindad coseno (eps).")
    parser.add_argument("--min-samples", type=int, default=6, help="Vecinos mínimos para punto núcleo.")
    parser.add_argument("--max-features", type=int, default=1000, help="Tamaño máximo del vocabulario TF-IDF.")
    parser.add_argument("--ngram-max", type=int, default=2, help="N-grama máximo (1 o 2).")
    args = parser.parse_args()

    entrenar_desde_cli(
        eps=args.eps,
        min_samples=args.min_samples,
        max_features=args.max_features,
        ngram_max=args.ngram_max,
    )
