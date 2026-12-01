"""
FASE 5A · Clustering basado en Grafos: Grafo kNN (Coseno) + Comunidades Leiden
No requiere fijar k a priori; la resolución controla la granularidad temática.
"""

from typing import Dict, List, Tuple, Any
import numpy as np
import igraph as ig
import leidenalg as la
from sklearn.neighbors import NearestNeighbors


def build_knn_igraph(X: np.ndarray, k_neighbors: int = 15, metric: str = "cosine") -> ig.Graph:
    """Construye un grafo no dirigido ponderado por similitud coseno (1 - dist)."""
    n_samples = X.shape[0]
    nn = NearestNeighbors(n_neighbors=min(k_neighbors + 1, n_samples), metric=metric)
    nn.fit(X)
    distances, indices = nn.kneighbors(X)

    edge_weights: Dict[Tuple[int, int], float] = {}
    for i in range(n_samples):
        for dist, j in zip(distances[i][1:], indices[i][1:]):
            j_int = int(j)
            if i == j_int:
                continue
            pair = (i, j_int) if i < j_int else (j_int, i)
            sim = float(max(1e-6, 1.0 - dist)) if metric == "cosine" else float(1.0 / (1.0 + dist))
            # Reforzar aristas mutuas o conservar similitud máxima
            if pair not in edge_weights or sim > edge_weights[pair]:
                edge_weights[pair] = sim

    edges = list(edge_weights.keys())
    weights = [edge_weights[e] for e in edges]

    graph = ig.Graph(n=n_samples, edges=edges, directed=False)
    graph.es["weight"] = weights
    return graph


def run_leiden(
    X: np.ndarray,
    k_neighbors: int = 15,
    resolution: float = 0.8,
    metric: str = "cosine",
    seed: int = 42,
) -> Dict[str, Any]:
    """Ejecuta Leiden sobre grafo kNN y retorna etiquetas y modularidad."""
    graph = build_knn_igraph(X, k_neighbors=k_neighbors, metric=metric)
    partition = la.find_partition(
        graph,
        la.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        seed=seed,
    )
    labels = np.array(partition.membership, dtype=np.int32)
    n_clusters = int(len(np.unique(labels)))
    return {
        "labels": labels,
        "n_clusters": n_clusters,
        "modularity": round(float(partition.modularity), 4),
        "k_neighbors": k_neighbors,
        "resolution": resolution,
    }


def sweep_leiden_resolutions(
    X: np.ndarray,
    resolutions: List[float] = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5],
    k_neighbors: int = 15,
    metric: str = "cosine",
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Barrido de resolución reutilizando el mismo grafo kNN."""
    graph = build_knn_igraph(X, k_neighbors=k_neighbors, metric=metric)
    results = []
    for res in resolutions:
        partition = la.find_partition(
            graph,
            la.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=res,
            seed=seed,
        )
        labels = np.array(partition.membership, dtype=np.int32)
        results.append({
            "resolution": res,
            "n_clusters": int(len(np.unique(labels))),
            "modularity": round(float(partition.modularity), 4),
            "labels": labels,
        })
    return results
