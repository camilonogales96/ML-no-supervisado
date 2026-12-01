"""
Genera y persiste el bundle de inferencia (Scaler + UMAP + GMM + LOF novelty=True)
en models/inference_bundle.joblib para clasificar pedidos nuevos en tiempo real desde demo.py.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import umap
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import normalize

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.vectorization.ppmi_svd import PPMISVDVectorizer
from src.vectorization.structural_features import StructuralFeatureExtractor
from src.evaluation.metrics import extract_cluster_keywords_log_odds


def main() -> None:
    corpus_path = os.path.join(PROJECT_ROOT, "data", "processed", "corpus_pedidos.csv")
    ontology_path = os.path.join(PROJECT_ROOT, "data", "raw", "menu_ontology.json")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    bundle_path = os.path.join(models_dir, "inference_bundle.joblib")

    df = pd.read_csv(corpus_path)
    raw_texts = df["texto"].tolist()
    toks_base = [json.loads(x) for x in df["tokens_base"]]
    toks_nostop = [json.loads(x) for x in df["tokens_nostop"]]

    # 1. Cargar PPMI+SVD ya entrenado y reajustar scaler estructural
    ppmi_vec = PPMISVDVectorizer.load(
        os.path.join(models_dir, "vocab_nostop.json"),
        os.path.join(models_dir, "ppmi_svd_nostop.npz"),
    )
    X_ppmi = ppmi_vec.transform(toks_nostop)

    struct_ext = StructuralFeatureExtractor(ontology_path)
    _, X_struct = struct_ext.fit_transform(raw_texts, toks_base, toks_nostop)

    X_ppmi_struct = normalize(np.hstack([X_ppmi, X_struct]), norm="l2").astype(np.float32)

    # 2. Ajustar UMAP para transformación de textos nuevos
    print("Ajustando UMAP (12D coseno) para inferencia...")
    umap_model = umap.UMAP(
        n_components=12,
        n_neighbors=20,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    Z_umap = normalize(umap_model.fit_transform(X_ppmi_struct), norm="l2").astype(np.float32)

    # 3. Ajustar GMM (k=12) sobre espacio UMAP
    print("Ajustando GMM (k=12)...")
    gmm_model = GaussianMixture(
        n_components=12,
        covariance_type="full",
        n_init=5,
        reg_covar=1e-5,
        random_state=42,
    )
    gmm_labels = gmm_model.fit_predict(Z_umap)

    # 4. Ajustar LOF (novelty=True) sobre espacio pre-UMAP (mayor sensibilidad a atípicos)
    print("Ajustando LOF (novelty=True, k=50, coseno)...")
    lof_model = LocalOutlierFactor(
        n_neighbors=50,
        metric="cosine",
        contamination=0.05,
        novelty=True,
    )
    lof_model.fit(X_ppmi_struct)

    # 5. Perfil de palabras clave (Log-Odds) de cada clúster GMM
    cluster_keywords = extract_cluster_keywords_log_odds(toks_nostop, gmm_labels, top_n=7)
    cluster_sizes = {int(c): int((gmm_labels == c).sum()) for c in np.unique(gmm_labels)}

    bundle = {
        "scaler": struct_ext.scaler,
        "umap_model": umap_model,
        "gmm_model": gmm_model,
        "lof_model": lof_model,
        "cluster_keywords": cluster_keywords,
        "cluster_sizes": cluster_sizes,
        "corpus_texts": raw_texts,
        "corpus_vectors": X_ppmi_struct,
    }
    joblib.dump(bundle, bundle_path, compress=3)
    print(f"Bundle de inferencia guardado en: {bundle_path}")


if __name__ == "__main__":
    main()
