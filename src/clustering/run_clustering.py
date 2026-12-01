"""
FASE 4 + FASE 5 · Orquestador de Reducción Dimensional, Clustering y Atípicos
1. Aplica UMAP (coseno, 12D) sobre las representaciones y mide estabilidad por semilla.
2. Entrena Autoencoder Denoising (MLP PyTorch) como contraste profundo.
3. Ejecuta Leiden sobre grafo kNN (barrido de resolución) y GMM (barrido por BIC).
4. Ejecuta Local Outlier Factor (LOF) independiente y calcula intersección con clústeres.
"""

import os
import sys
import json
import numpy as np
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score, silhouette_score

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.reduction.umap_reducer import reduce_umap, measure_umap_seed_stability
from src.reduction.denoising_ae import train_denoising_autoencoder
from src.clustering.leiden_knn import sweep_leiden_resolutions, run_leiden
from src.clustering.gmm_clusterer import sweep_gmm_k
from src.clustering.lof_outliers import detect_outliers_lof, compute_cluster_outlier_intersection


def safe_intrinsic_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    n_unique = len(np.unique(labels))
    if n_unique < 2 or n_unique >= len(X):
        return {"davies_bouldin": None, "calinski_harabasz": None, "silhouette_cosine": None}
    return {
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
        "silhouette_cosine": round(float(silhouette_score(X, labels, metric="cosine")), 4),
    }


def main() -> None:
    vec_path = os.path.join(PROJECT_ROOT, "data", "processed", "vectors_pedidos.npz")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    out_umap_npz = os.path.join(PROJECT_ROOT, "data", "processed", "reduced_spaces.npz")
    out_clust_npz = os.path.join(PROJECT_ROOT, "data", "processed", "clustering_outputs.npz")
    summary_json = os.path.join(PROJECT_ROOT, "reports", "phase4_5_summary.json")

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.dirname(summary_json), exist_ok=True)

    vecs = np.load(vec_path)
    rep_keys = [
        "ppmi_nostop",
        "ppmi_base",
        "fasttext_nostop",
        "fasttext_base",
        "struct",
        "ppmi_struct",
        "fasttext_struct",
        "all_concat",
    ]

    # === FASE 4: UMAP 12D + Estabilidad por semilla + Autoencoder Denoising ===
    print("=== FASE 4 · REDUCCIÓN NO LINEAL (UMAP + AUTOENCODER DENOISING) ===")
    umap_spaces = {}
    for key in rep_keys:
        print(f"Reduciendo {key} {vecs[key].shape} -> UMAP 12D...")
        umap_spaces[f"umap_{key}"] = reduce_umap(
            vecs[key], n_components=12, n_neighbors=20, min_dist=0.0, metric="cosine", random_state=42
        )

    # Proyección 2D de la representación combinada principal
    umap_spaces["umap2d_ppmi_struct"] = reduce_umap(
        vecs["ppmi_struct"], n_components=2, n_neighbors=20, min_dist=0.15, metric="cosine", random_state=42
    )

    seed_stab = measure_umap_seed_stability(vecs["ppmi_struct"], seeds=[42, 7, 123], n_components=12)
    print(f"Estabilidad UMAP (kNN Jaccard entre semillas): {seed_stab}")

    # Autoencoder Denoising sobre all_concat (143D -> 12D)
    X_ae_latent, ae_loss = train_denoising_autoencoder(
        vecs["all_concat"],
        latent_dim=12,
        epochs=60,
        save_path=os.path.join(models_dir, "denoising_ae.pt"),
    )
    umap_spaces["ae_latent"] = X_ae_latent
    print(f"Autoencoder Denoising entrenado | Loss reconstrucción MSE: {ae_loss}")

    np.savez_compressed(out_umap_npz, **umap_spaces)

    # === FASE 5: LEIDEN kNN, GMM y LOF ===
    print("\n=== FASE 5 · CLUSTERING (LEIDEN + GMM) Y ATÍPICOS (LOF) ===")
    X_main = umap_spaces["umap_ppmi_struct"]

    # 5A. Barrido de resolución Leiden sobre espacio principal (UMAP de PPMI+Estructurales)
    leiden_sweep = sweep_leiden_resolutions(
        X_main, resolutions=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2], k_neighbors=15, metric="cosine", seed=42
    )
    print("\nBarrido Leiden (UMAP ppmi_struct):")
    leiden_report = []
    best_leiden = None
    best_score = -1e9
    for r in leiden_sweep:
        m = safe_intrinsic_metrics(X_main, r["labels"])
        entry = {
            "resolution": r["resolution"],
            "n_clusters": r["n_clusters"],
            "modularity": r["modularity"],
            **m,
        }
        leiden_report.append(entry)
        print(f"  res={r['resolution']:.1f} | clusters={r['n_clusters']:2d} | mod={r['modularity']:.4f} | DB={m['davies_bouldin']} | CH={m['calinski_harabasz']}")
        # Priorizar modularidad con granularidad operable (3 a 15 clústeres)
        if 3 <= r["n_clusters"] <= 15 and r["modularity"] > best_score:
            best_score = r["modularity"]
            best_leiden = r

    if best_leiden is None:
        best_leiden = max(leiden_sweep, key=lambda x: x["modularity"])

    # 5B. Barrido GMM (EM + BIC) sobre espacio principal
    gmm_sweep = sweep_gmm_k(X_main, k_values=list(range(2, 13)), covariance_type="full", random_state=42)
    print("\nBarrido GMM (UMAP ppmi_struct):")
    gmm_report = []
    for r in gmm_sweep["runs"]:
        m = safe_intrinsic_metrics(X_main, r["labels"])
        entry = {
            "k": r["n_components"],
            "bic": r["bic"],
            "aic": r["aic"],
            **m,
        }
        gmm_report.append(entry)
        print(f"  k={r['n_components']:2d} | BIC={r['bic']:9.2f} | DB={m['davies_bouldin']} | CH={m['calinski_harabasz']}")
    best_gmm = gmm_sweep["best"]

    # 5C. Detección de atípicos independiente con LOF
    lof_res = detect_outliers_lof(X_main, n_neighbors=20, contamination=0.05, metric="cosine")
    inter_leiden = compute_cluster_outlier_intersection(best_leiden["labels"], lof_res["is_outlier"])
    inter_gmm = compute_cluster_outlier_intersection(best_gmm["labels"], lof_res["is_outlier"])
    print(f"\nLOF Atípicos: {lof_res['n_outliers']} pedidos ({lof_res['outlier_pct']}%)")

    # 5D. Contraste profundo: Autoencoder Denoising + GMM
    ae_gmm_sweep = sweep_gmm_k(X_ae_latent, k_values=list(range(2, 13)), covariance_type="full", random_state=42)
    best_ae_gmm = ae_gmm_sweep["best"]
    ae_metrics = safe_intrinsic_metrics(X_ae_latent, best_ae_gmm["labels"])
    print(f"\nContraste AE Denoising + GMM (k={best_ae_gmm['n_components']}): BIC={best_ae_gmm['bic']} | DB={ae_metrics['davies_bouldin']} | CH={ae_metrics['calinski_harabasz']}")

    # Guardar salidas principales
    np.savez_compressed(
        out_clust_npz,
        leiden_labels=best_leiden["labels"],
        gmm_labels=best_gmm["labels"],
        gmm_probs=best_gmm["probs"],
        ae_gmm_labels=best_ae_gmm["labels"],
        lof_is_outlier=lof_res["is_outlier"],
        lof_scores=lof_res["anomaly_scores"],
    )

    summary = {
        "umap_seed_stability": seed_stab,
        "denoising_ae_mse": ae_loss,
        "leiden_sweep": leiden_report,
        "best_leiden": {
            "resolution": best_leiden["resolution"],
            "n_clusters": best_leiden["n_clusters"],
            "modularity": best_leiden["modularity"],
            **safe_intrinsic_metrics(X_main, best_leiden["labels"]),
        },
        "gmm_sweep": gmm_report,
        "best_gmm": {
            "k": best_gmm["n_components"],
            "bic": best_gmm["bic"],
            **safe_intrinsic_metrics(X_main, best_gmm["labels"]),
        },
        "lof": {
            "n_outliers": lof_res["n_outliers"],
            "outlier_pct": lof_res["outlier_pct"],
            "intersection_leiden": inter_leiden,
            "intersection_gmm": inter_gmm,
        },
        "contrast_ae_gmm": {
            "k": best_ae_gmm["n_components"],
            "bic": best_ae_gmm["bic"],
            **ae_metrics,
        },
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nResumen Fase 4-5 guardado en: {summary_json}")


if __name__ == "__main__":
    main()
