"""
FASE 2 · Exploración Lingüística de Datos (EDA) y Medida de Similitud
- Distribución de longitud de pedidos (tokens base vs. sin stopwords).
- Tamaño de vocabulario, diversidad léxica (TTR) y Ley de Zipf.
- Top términos omnipresentes vs. términos raros (justificación de stopwords de cortesía).
- Comparación empírica: Similitud del Coseno vs. Distancia Euclidiana (sin usar TF-IDF).
"""

import os
import sys
import json
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def compute_corpus_stats(df: pd.DataFrame, col: str) -> dict:
    token_lists = [json.loads(x) for x in df[col]]
    all_tokens = [tok for toks in token_lists for tok in toks]
    lengths = [len(toks) for toks in token_lists]
    freqs = Counter(all_tokens)

    total_tokens = len(all_tokens)
    vocab_size = len(freqs)
    ttr = vocab_size / total_tokens if total_tokens > 0 else 0.0
    hapax = sum(1 for _, c in freqs.items() if c == 1)

    return {
        "n_docs": len(df),
        "total_tokens": total_tokens,
        "vocab_size": vocab_size,
        "ttr": round(ttr, 4),
        "hapax_legomena": hapax,
        "len_mean": round(float(np.mean(lengths)), 2),
        "len_std": round(float(np.std(lengths)), 2),
        "len_min": int(np.min(lengths)),
        "len_p50": int(np.percentile(lengths, 50)),
        "len_p95": int(np.percentile(lengths, 95)),
        "len_max": int(np.max(lengths)),
        "top_25": freqs.most_common(25),
        "freqs": freqs,
        "lengths": lengths,
        "token_lists": token_lists,
    }


def plot_length_distribution(stats_base: dict, stats_nostop: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.histplot(stats_base["lengths"], bins=25, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Longitud de pedidos (tokens completos)")
    axes[0].set_xlabel("Número de tokens")
    axes[0].set_ylabel("Frecuencia")

    sns.histplot(stats_nostop["lengths"], bins=25, kde=True, ax=axes[1], color="#1b7f5c")
    axes[1].set_title("Longitud sin stopwords de cortesía")
    axes[1].set_xlabel("Número de tokens")
    axes[1].set_ylabel("Frecuencia")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_zipf_and_top_terms(stats_base: dict, stats_nostop: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Curva de Zipf (log-log)
    counts_sorted = np.array(sorted(stats_base["freqs"].values(), reverse=True))
    ranks = np.arange(1, len(counts_sorted) + 1)
    axes[0].loglog(ranks, counts_sorted, marker=".", linestyle="none", alpha=0.7, color="#3b4cc0")
    axes[0].set_title("Ley de Zipf (corpus base, escala log-log)")
    axes[0].set_xlabel("Rango (log)")
    axes[0].set_ylabel("Frecuencia (log)")
    axes[0].grid(True, alpha=0.3)

    # 2. Top-15 con stopwords
    top_b = stats_base["top_25"][:15]
    words_b, cnts_b = zip(*top_b)
    sns.barplot(x=list(cnts_b), y=list(words_b), ax=axes[1], color="#d95f02")
    axes[1].set_title("Top 15 términos (con cortesías)")
    axes[1].set_xlabel("Frecuencia")

    # 3. Top-15 sin stopwords
    top_n = stats_nostop["top_25"][:15]
    words_n, cnts_n = zip(*top_n)
    sns.barplot(x=list(cnts_n), y=list(words_n), ax=axes[2], color="#1b9e77")
    axes[2].set_title("Top 15 términos (sin stopwords de cortesía)")
    axes[2].set_xlabel("Frecuencia")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_cosine_vs_euclidean(token_lists: list, out_path: str, sample_size: int = 300) -> dict:
    """
    Demuestra sobre vectores de conteo de vocabulario (BoW sin TF-IDF)
    por qué la distancia coseno preserva mejor la orientación temática que la euclidiana
    cuando hay documentos de longitudes distintas.
    """
    vocab = sorted({t for toks in token_lists for t in toks})
    w2i = {w: i for i, w in enumerate(vocab)}

    rng = np.random.default_rng(42)
    idx = rng.choice(len(token_lists), size=min(sample_size, len(token_lists)), replace=False)

    mat = np.zeros((len(idx), len(vocab)), dtype=np.float32)
    for row_i, doc_i in enumerate(idx):
        for tok in token_lists[doc_i]:
            mat[row_i, w2i[tok]] += 1.0

    # Distancias sobre pares aleatorios
    cos_d = cosine_distances(mat)
    euc_d = euclidean_distances(mat)

    triu = np.triu_indices_from(cos_d, k=1)
    cos_vals = cos_d[triu]
    euc_vals = euc_d[triu]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(cos_vals, bins=35, ax=axes[0], color="#7570b3")
    axes[0].set_title("Distribución Distancia Coseno (1 - cos)")
    axes[0].set_xlabel("Distancia coseno")

    sns.histplot(euc_vals, bins=35, ax=axes[1], color="#e7298a")
    axes[1].set_title("Distribución Distancia Euclidiana (sensible a longitud)")
    axes[1].set_xlabel("Distancia euclidiana")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return {
        "cosine_dist_mean": round(float(np.mean(cos_vals)), 4),
        "cosine_dist_std": round(float(np.std(cos_vals)), 4),
        "euclidean_dist_mean": round(float(np.mean(euc_vals)), 4),
        "euclidean_dist_std": round(float(np.std(euc_vals)), 4),
    }


def run_eda(corpus_csv: str, figures_dir: str, summary_json: str) -> None:
    os.makedirs(figures_dir, exist_ok=True)
    df = pd.read_csv(corpus_csv)

    stats_base = compute_corpus_stats(df, "tokens_base")
    stats_nostop = compute_corpus_stats(df, "tokens_nostop")

    plot_length_distribution(
        stats_base, stats_nostop, os.path.join(figures_dir, "eda_length_distribution.png")
    )
    plot_zipf_and_top_terms(
        stats_base, stats_nostop, os.path.join(figures_dir, "eda_zipf_top_terms.png")
    )
    sim_stats = plot_cosine_vs_euclidean(
        stats_nostop["token_lists"], os.path.join(figures_dir, "eda_cosine_vs_euclidean.png")
    )

    summary = {
        "corpus_file": os.path.basename(corpus_csv),
        "con_stopwords": {k: v for k, v in stats_base.items() if k not in ("freqs", "lengths", "token_lists")},
        "sin_stopwords": {k: v for k, v in stats_nostop.items() if k not in ("freqs", "lengths", "token_lists")},
        "similarity_comparison": sim_stats,
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== RESUMEN EDA LINGÜÍSTICO ===")
    print(f"Documentos totales : {summary['con_stopwords']['n_docs']}")
    print(f"Vocabulario (base) : {summary['con_stopwords']['vocab_size']} | TTR: {summary['con_stopwords']['ttr']} | Longitud media: {summary['con_stopwords']['len_mean']}")
    print(f"Vocabulario (nostop): {summary['sin_stopwords']['vocab_size']} | TTR: {summary['sin_stopwords']['ttr']} | Longitud media: {summary['sin_stopwords']['len_mean']}")
    print(f"Hapax (freq=1)     : base={summary['con_stopwords']['hapax_legomena']}, nostop={summary['sin_stopwords']['hapax_legomena']}")
    print(f"Distancia Coseno   : media={sim_stats['cosine_dist_mean']}, std={sim_stats['cosine_dist_std']}")
    print(f"Distancia Euclid.  : media={sim_stats['euclidean_dist_mean']}, std={sim_stats['euclidean_dist_std']}")
    print(f"Gráficas guardadas en: {figures_dir}")


if __name__ == "__main__":
    corpus_path = os.path.join(PROJECT_ROOT, "data", "processed", "corpus_pedidos.csv")
    figs_dir = os.path.join(PROJECT_ROOT, "reports", "figures")
    out_summary = os.path.join(PROJECT_ROOT, "reports", "eda_summary.json")
    run_eda(corpus_path, figs_dir, out_summary)
