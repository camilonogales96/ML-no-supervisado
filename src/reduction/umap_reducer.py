"""
FASE 4 · Reducción de Dimensionalidad No Lineal con UMAP
- Proyecta representaciones vectoriales a 12 dimensiones (metric='cosine', min_dist=0.0)
  para estabilizar la geometría antes de Leiden/GMM/LOF.
- Proyecta opcionalmente a 2D (min_dist=0.15) para inspección/visualización.
- Evalúa estabilidad entre semillas aleatorias.
"""

from typing import Dict, List, Tuple
import numpy as np
import umap
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def reduce_umap(
    X: np.ndarray,
    n_components: int = 12,
    n_neighbors: int = 20,
    min_dist: float = 0.0,
    metric: str = "cosine",
    random_state: int = 42,
) -> np.ndarray:
    """Aplica UMAP y normaliza L2 si el espacio es para clustering."""
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    Z = reducer.fit_transform(X).astype(np.float32)
    return normalize(Z, norm="l2").astype(np.float32)


def measure_umap_seed_stability(
    X: np.ndarray,
    seeds: List[int] = [42, 7, 123],
    n_components: int = 12,
    n_neighbors: int = 20,
    k_eval: int = 15,
) -> Dict[str, float]:
    """
    Mide la variabilidad entre semillas de UMAP calculando el solapamiento medio
    de los k-vecinos más cercanos entre ejecuciones.
    """
    embeddings = [
        reduce_umap(X, n_components=n_components, n_neighbors=n_neighbors, random_state=s)
        for s in seeds
    ]
    knn_sets = []
    for Z in embeddings:
        nn = NearestNeighbors(n_neighbors=k_eval + 1, metric="cosine").fit(Z)
        _, indices = nn.kneighbors(Z)
        knn_sets.append([set(row[1:]) for row in indices])

    overlaps = []
    for a in range(len(seeds)):
        for b in range(a + 1, len(seeds)):
            jaccard_list = [
                len(knn_sets[a][i] & knn_sets[b][i]) / len(knn_sets[a][i] | knn_sets[b][i])
                for i in range(len(X))
            ]
            overlaps.append(float(np.mean(jaccard_list)))

    return {
        "knn_jaccard_mean": round(float(np.mean(overlaps)), 4),
        "knn_jaccard_std": round(float(np.std(overlaps)), 4),
    }
