"""
FASE 6 · Métricas Intrínsecas, Estabilidad por Bootstrap (ARI) y Coherencia NPMI
Evaluación 100% sin etiquetas ni TF-IDF.
"""

import math
from collections import Counter
from typing import List, Dict, Tuple, Any
import numpy as np
from sklearn.metrics import (
    davies_bouldin_score,
    calinski_harabasz_score,
    silhouette_score,
    adjusted_rand_score,
)


def compute_intrinsic_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    n_clusters = int(len(np.unique(labels)))
    if n_clusters < 2 or n_clusters >= len(X):
        return {
            "n_clusters": n_clusters,
            "davies_bouldin": None,
            "calinski_harabasz": None,
            "silhouette_cosine": None,
        }
    return {
        "n_clusters": n_clusters,
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
        "silhouette_cosine": round(float(silhouette_score(X, labels, metric="cosine")), 4),
    }


def extract_cluster_keywords_log_odds(
    token_lists: List[List[str]],
    labels: np.ndarray,
    top_n: int = 10,
    alpha: float = 0.5,
) -> Dict[int, List[Tuple[str, float]]]:
    """
    Extrae las palabras más distintivas de cada clúster usando Log-Odds Ratio
    con suavizado de Dirichlet (sin usar TF-IDF).
    """
    global_counts = Counter(tok for doc in token_lists for tok in doc)
    total_global = sum(global_counts.values())

    cluster_keywords: Dict[int, List[Tuple[str, float]]] = {}
    for cid in sorted(int(c) for c in np.unique(labels)):
        idx = np.where(labels == cid)[0]
        c_counts = Counter(tok for i in idx for tok in token_lists[i])
        total_c = sum(c_counts.values())
        rest_total = max(1, total_global - total_c)

        scores = []
        v_size = len(global_counts)
        for word, cnt_c in c_counts.items():
            if cnt_c < 3:
                continue
            cnt_rest = global_counts[word] - cnt_c
            p_c = (cnt_c + alpha) / (total_c + alpha * v_size)
            p_r = (cnt_rest + alpha) / (rest_total + alpha * v_size)
            log_odds = math.log(p_c / p_r)
            scores.append((word, round(log_odds, 4)))

        scores.sort(key=lambda x: x[1], reverse=True)
        cluster_keywords[cid] = scores[:top_n]
    return cluster_keywords


def compute_npmi_coherence(
    token_lists: List[List[str]],
    cluster_keywords: Dict[int, List[Tuple[str, float]]],
) -> Dict[str, Any]:
    """
    Calcula la coherencia NPMI (Normalized Pointwise Mutual Information)
    de las palabras clave descubiertas en cada clúster usando co-ocurrencias por documento.
    """
    n_docs = len(token_lists)
    doc_sets = [set(doc) for doc in token_lists]
    df_counts = Counter(w for s in doc_sets for w in s)

    pair_counts: Counter = Counter()
    for s in doc_sets:
        words = sorted(s)
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                pair_counts[(words[i], words[j])] += 1

    per_cluster_npmi: Dict[int, float] = {}
    for cid, kw_list in cluster_keywords.items():
        words = [w for w, _ in kw_list[:10]]
        if len(words) < 2:
            per_cluster_npmi[cid] = 0.0
            continue

        npmi_vals = []
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                w1, w2 = (words[i], words[j]) if words[i] < words[j] else (words[j], words[i])
                c_pair = pair_counts.get((w1, w2), 0)
                if c_pair == 0:
                    npmi_vals.append(-1.0)
                    continue
                p_pair = c_pair / n_docs
                p1 = df_counts[w1] / n_docs
                p2 = df_counts[w2] / n_docs
                pmi = math.log(p_pair / (p1 * p2))
                denom = -math.log(p_pair)
                npmi_vals.append(pmi / denom if denom > 0 else 0.0)

        per_cluster_npmi[cid] = round(float(np.mean(npmi_vals)), 4)

    vals = list(per_cluster_npmi.values())
    return {
        "npmi_mean": round(float(np.mean(vals)), 4) if vals else 0.0,
        "per_cluster": per_cluster_npmi,
    }


def bootstrap_stability_ari(
    X: np.ndarray,
    cluster_fn,
    n_iterations: int = 8,
    sample_frac: float = 0.8,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Mide la estabilidad de asignaciones mediante submuestreo bootstrap sin reemplazo
    (evita colisiones artificiales de distancia 0 en grafos kNN) y Adjusted Rand Index (ARI).
    """
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]
    sub_size = int(n_samples * sample_frac)

    runs_idx = []
    runs_labels = []
    for it in range(n_iterations):
        idx = np.sort(rng.choice(n_samples, size=sub_size, replace=False))
        labels = cluster_fn(X[idx], seed=seed + it)
        runs_idx.append(idx)
        runs_labels.append(dict(zip(idx.tolist(), labels.tolist())))

    ari_scores = []
    for i in range(n_iterations):
        for j in range(i + 1, n_iterations):
            common = sorted(set(runs_idx[i]) & set(runs_idx[j]))
            if len(common) < 10:
                continue
            l1 = [runs_labels[i][k] for k in common]
            l2 = [runs_labels[j][k] for k in common]
            ari_scores.append(float(adjusted_rand_score(l1, l2)))

    return {
        "bootstrap_ari_mean": round(float(np.mean(ari_scores)), 4),
        "bootstrap_ari_std": round(float(np.std(ari_scores)), 4),
    }
