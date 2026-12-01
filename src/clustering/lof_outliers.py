"""
FASE 5C · Detección de Pedidos Atípicos (Outliers) con Local Outlier Factor (LOF)
Opera de forma independiente al clustering comparando la densidad local de cada pedido
frente a sus k vecinos más cercanos bajo distancia del coseno.
"""

from typing import Dict, Any
import numpy as np
from sklearn.neighbors import LocalOutlierFactor


def detect_outliers_lof(
    X: np.ndarray,
    n_neighbors: int = 20,
    contamination: float = 0.05,
    metric: str = "cosine",
) -> Dict[str, Any]:
    """Ejecuta LOF y retorna máscara booleana de atípicos y puntajes de anomalía."""
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        metric=metric,
        contamination=contamination,
    )
    preds = lof.fit_predict(X)
    is_outlier = preds == -1
    # Mayor puntaje = más anómalo
    anomaly_scores = (-lof.negative_outlier_factor_).astype(np.float32)

    return {
        "is_outlier": is_outlier,
        "n_outliers": int(is_outlier.sum()),
        "outlier_pct": round(float(is_outlier.mean() * 100.0), 2),
        "anomaly_scores": anomaly_scores,
        "n_neighbors": n_neighbors,
        "contamination": contamination,
    }


def compute_cluster_outlier_intersection(labels: np.ndarray, is_outlier: np.ndarray) -> Dict[int, Dict[str, Any]]:
    """Calcula la intersección de atípicos LOF dentro de cada clúster descubierto."""
    summary: Dict[int, Dict[str, Any]] = {}
    for cid in sorted(int(c) for c in np.unique(labels)):
        mask = labels == cid
        size = int(mask.sum())
        n_out = int((mask & is_outlier).sum())
        summary[cid] = {
            "cluster_size": size,
            "lof_outliers": n_out,
            "outlier_rate_pct": round((n_out / size) * 100.0, 2) if size > 0 else 0.0,
        }
    return summary
