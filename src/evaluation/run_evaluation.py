"""
FASE 6 · Evaluación Global, Estudio de Ablación, Bootstrap ARI y Coherencia NPMI
Ejecuta la comparación completa exigida en la propuesta:
1. PPMI+SVD vs FastText vs Features estructurales vs Combinaciones.
2. Con vs sin UMAP.
3. Con vs sin eliminación de stopwords del dominio.
4. Leiden kNN vs GMM vs Contraste Autoencoder Denoising + GMM.
5. Evaluación de atípicos (LOF) y auditoría post-hoc (sin usar en entrenamiento).
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.clustering.leiden_knn import run_leiden
from src.clustering.gmm_clusterer import fit_gmm, sweep_gmm_k
from src.clustering.lof_outliers import detect_outliers_lof
from src.evaluation.metrics import (
    compute_intrinsic_metrics,
    extract_cluster_keywords_log_odds,
    compute_npmi_coherence,
    bootstrap_stability_ari,
)


def evaluate_config(
    name: str,
    X: np.ndarray,
    token_lists: list,
    method: str,
    resolution: float = 0.6,
    k_gmm: int = 6,
) -> dict:
    if method == "leiden":
        res = run_leiden(X, k_neighbors=15, resolution=resolution, metric="cosine", seed=42)
        labels = res["labels"]
        extra = {"modularity": res["modularity"]}
        boot = bootstrap_stability_ari(
            X,
            lambda sub_X, seed: run_leiden(sub_X, k_neighbors=15, resolution=resolution, metric="cosine", seed=seed)["labels"],
            n_iterations=8,
        )
    else:
        res = fit_gmm(X, n_components=k_gmm, covariance_type="full", random_state=42)
        labels = res["labels"]
        extra = {"bic": res["bic"]}
        boot = bootstrap_stability_ari(
            X,
            lambda sub_X, seed: fit_gmm(sub_X, n_components=k_gmm, covariance_type="full", random_state=seed)["labels"],
            n_iterations=8,
        )

    intr = compute_intrinsic_metrics(X, labels)
    kws = extract_cluster_keywords_log_odds(token_lists, labels, top_n=8)
    npmi = compute_npmi_coherence(token_lists, kws)

    return {
        "config": name,
        "method": method,
        **intr,
        **extra,
        **boot,
        "npmi_mean": npmi["npmi_mean"],
        "labels": labels,
        "keywords": kws,
    }


def plot_sweeps_and_ablation(phase4_5: dict, ablation_df: pd.DataFrame, figs_dir: str) -> None:
    os.makedirs(figs_dir, exist_ok=True)

    # 1. Barrido GMM (BIC y Davies-Bouldin)
    gmm_df = pd.DataFrame(phase4_5["gmm_sweep"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(gmm_df["k"], gmm_df["bic"], marker="o", color="#2b5c8f")
    axes[0].set_title("GMM · Selección de k por BIC (menor es mejor)")
    axes[0].set_xlabel("Número de componentes (k)")
    axes[0].set_ylabel("BIC")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(gmm_df["k"], gmm_df["davies_bouldin"], marker="s", color="#d95f02")
    axes[1].set_title("GMM · Índice Davies-Bouldin vs k (menor es mejor)")
    axes[1].set_xlabel("Número de componentes (k)")
    axes[1].set_ylabel("Davies-Bouldin")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "eval_gmm_sweep.png"), dpi=150)
    plt.close()

    # 2. Barrido Leiden (Modularidad y n_clusters)
    lei_df = pd.DataFrame(phase4_5["leiden_sweep"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(lei_df["resolution"], lei_df["modularity"], marker="o", color="#1b9e77")
    axes[0].set_title("Leiden kNN · Modularidad vs Resolución")
    axes[0].set_xlabel("Resolución")
    axes[0].set_ylabel("Modularidad")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(lei_df["resolution"], lei_df["n_clusters"], marker="^", color="#7570b3")
    axes[1].set_title("Leiden kNN · Comunidades Descubiertas vs Resolución")
    axes[1].set_xlabel("Resolución")
    axes[1].set_ylabel("Número de comunidades")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "eval_leiden_sweep.png"), dpi=150)
    plt.close()

    # 3. Comparativa Ablación (Bootstrap ARI y Calinski-Harabasz)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(data=ablation_df, y="config", x="bootstrap_ari_mean", ax=axes[0], color="#3b4cc0")
    axes[0].set_title("Estabilidad Bootstrap (ARI medio)")
    axes[0].set_xlabel("ARI")
    axes[0].set_xlim(0, 1.0)

    sns.barplot(data=ablation_df, y="config", x="npmi_mean", ax=axes[1], color="#1b7f5c")
    axes[1].set_title("Coherencia Temática (NPMI medio)")
    axes[1].set_xlabel("NPMI")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "eval_ablation_comparison.png"), dpi=150)
    plt.close()


def main() -> None:
    corpus_path = os.path.join(PROJECT_ROOT, "data", "processed", "corpus_pedidos.csv")
    audit_path = os.path.join(PROJECT_ROOT, "data", "processed", "audit_pedidos.csv")
    vec_path = os.path.join(PROJECT_ROOT, "data", "processed", "vectors_pedidos.npz")
    red_path = os.path.join(PROJECT_ROOT, "data", "processed", "reduced_spaces.npz")
    phase4_5_path = os.path.join(PROJECT_ROOT, "reports", "phase4_5_summary.json")
    figs_dir = os.path.join(PROJECT_ROOT, "reports", "figures")
    out_report_json = os.path.join(PROJECT_ROOT, "reports", "phase6_evaluation.json")
    out_ablation_csv = os.path.join(PROJECT_ROOT, "reports", "ablation_table.csv")

    df = pd.read_csv(corpus_path)
    audit_df = pd.read_csv(audit_path)
    vecs = np.load(vec_path)
    reds = np.load(red_path)
    with open(phase4_5_path, "r", encoding="utf-8") as f:
        phase4_5 = json.load(f)

    toks_nostop = [json.loads(x) for x in df["tokens_nostop"]]
    toks_base = [json.loads(x) for x in df["tokens_base"]]
    best_res = phase4_5["best_leiden"]["resolution"]
    best_k = phase4_5["best_gmm"]["k"]
    ae_k = phase4_5["contrast_ae_gmm"]["k"]

    configs = [
        ("1. PPMI+SVD (nostop) + UMAP + Leiden", reds["umap_ppmi_nostop"], toks_nostop, "leiden", best_res, best_k),
        ("2. FastText (nostop) + UMAP + Leiden", reds["umap_fasttext_nostop"], toks_nostop, "leiden", best_res, best_k),
        ("3. Estructurales + UMAP + Leiden", reds["umap_struct"], toks_nostop, "leiden", best_res, best_k),
        ("4. PPMI+Estruct (nostop) + UMAP + Leiden", reds["umap_ppmi_struct"], toks_nostop, "leiden", best_res, best_k),
        ("5. FastText+Estruct + UMAP + Leiden", reds["umap_fasttext_struct"], toks_nostop, "leiden", best_res, best_k),
        ("6. Todas Concat + UMAP + Leiden", reds["umap_all_concat"], toks_nostop, "leiden", best_res, best_k),
        ("7. SIN UMAP: PPMI+Estruct + Leiden", vecs["ppmi_struct"], toks_nostop, "leiden", best_res, best_k),
        ("8. CON Stopwords: PPMI (base) + UMAP + Leiden", reds["umap_ppmi_base"], toks_base, "leiden", best_res, best_k),
        ("9. PPMI+Estruct + UMAP + GMM", reds["umap_ppmi_struct"], toks_nostop, "gmm", best_res, best_k),
        ("10. Autoencoder Denoising + GMM", reds["ae_latent"], toks_nostop, "gmm", best_res, ae_k),
    ]

    print("=== FASE 6 · ESTUDIO DE ABLACIÓN Y MÉTRICAS SIN ETIQUETAS ===")
    results = []
    saved_outputs = {}
    for name, X_space, t_lists, method, res_val, k_val in configs:
        r = evaluate_config(name, X_space, t_lists, method, resolution=res_val, k_gmm=k_val)
        saved_outputs[name] = r
        row = {k: v for k, v in r.items() if k not in ("labels", "keywords")}
        results.append(row)

    ablation_df = pd.DataFrame(results)
    ablation_df.to_csv(out_ablation_csv, index=False, encoding="utf-8")
    print(ablation_df.to_string(index=False))

    plot_sweeps_and_ablation(phase4_5, ablation_df, figs_dir)

    # Perfilado por palabras clave (sin TF-IDF) del modelo principal (Config 4)
    main_res = saved_outputs["4. PPMI+Estruct (nostop) + UMAP + Leiden"]
    print("\n=== PERFIL DE CLÚSTERES (CONFIG 4: PPMI+ESTRUCT + UMAP + LEIDEN) ===")
    main_labels = main_res["labels"]
    cluster_profiles = {}
    for cid, kws in main_res["keywords"].items():
        size = int((main_labels == cid).sum())
        kw_str = ", ".join([f"{w} ({s})" for w, s in kws[:7]])
        ex_idx = np.where(main_labels == cid)[0][:2]
        ejemplos = [df["texto"].iloc[i] for i in ex_idx]
        print(f"Clúster {cid:2d} (n={size:3d}): {kw_str}")
        cluster_profiles[str(cid)] = {
            "size": size,
            "top_keywords_log_odds": kws,
            "sample_orders": ejemplos,
        }

    # Auditoría LOF post-hoc (solo verificación de capacidad de detección de atípicos inyectados)
    lof_res = detect_outliers_lof(reds["umap_ppmi_struct"], n_neighbors=20, contamination=0.05, metric="cosine")
    is_out = lof_res["is_outlier"]
    is_injected_outlier = audit_df["audit_intencion"].values == "outlier"
    tp_outliers = int((is_out & is_injected_outlier).sum())
    recall_outliers = tp_outliers / max(1, int(is_injected_outlier.sum()))

    top_lof_idx = np.argsort(-lof_res["anomaly_scores"])[:10]
    top_lof_examples = [
        {"texto": df["texto"].iloc[i], "score": round(float(lof_res["anomaly_scores"][i]), 3), "audit_source": audit_df["audit_source"].iloc[i]}
        for i in top_lof_idx
    ]
    print(f"\n=== AUDITORÍA LOF (POST-HOC) ===")
    print(f"Marcados LOF: {lof_res['n_outliers']} ({lof_res['outlier_pct']}%) | Recall sobre 100 outliers inyectados: {recall_outliers*100:.1f}% ({tp_outliers}/100)")

    final_report = {
        "ablation": results,
        "cluster_profiles_main": cluster_profiles,
        "lof_audit": {
            "n_flagged": lof_res["n_outliers"],
            "outlier_pct": lof_res["outlier_pct"],
            "injected_outliers_captured": tp_outliers,
            "injected_outliers_recall": round(recall_outliers, 4),
            "top_10_anomalies": top_lof_examples,
        },
    }
    with open(out_report_json, "w", encoding="utf-8") as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)

    print(f"\nTabla de ablación guardada en: {out_ablation_csv}")
    print(f"Reporte Fase 6 guardado en: {out_report_json}")


if __name__ == "__main__":
    main()
