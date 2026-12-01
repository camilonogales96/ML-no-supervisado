"""
FASE 3 · Orquestador de Vectorización (Sin TF-IDF)
Entrena desde cero PPMI+SVD, FastText propio (PyTorch) y Features Estructurales.
Genera representaciones individuales y concatenadas para ablación (con y sin stopwords).
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.vectorization.ppmi_svd import PPMISVDVectorizer
from src.vectorization.fasttext_scratch import FastTextScratchVectorizer
from src.vectorization.structural_features import StructuralFeatureExtractor


def main() -> None:
    corpus_path = os.path.join(PROJECT_ROOT, "data", "processed", "corpus_pedidos.csv")
    ontology_path = os.path.join(PROJECT_ROOT, "data", "raw", "menu_ontology.json")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    out_npz = os.path.join(PROJECT_ROOT, "data", "processed", "vectors_pedidos.npz")

    os.makedirs(models_dir, exist_ok=True)
    df = pd.read_csv(corpus_path)

    raw_texts = df["texto"].tolist()
    toks_base = [json.loads(x) for x in df["tokens_base"]]
    toks_nostop = [json.loads(x) for x in df["tokens_nostop"]]

    print(f"Vectorizando {len(df)} documentos...")

    # 1. Opción A · PPMI + SVD (sin stopwords y con stopwords para ablación)
    ppmi_nostop_vec = PPMISVDVectorizer(embedding_dim=64, window_size=4, min_freq=1)
    X_ppmi_nostop = ppmi_nostop_vec.fit_transform(toks_nostop)
    ppmi_nostop_vec.save(
        os.path.join(models_dir, "vocab_nostop.json"),
        os.path.join(models_dir, "ppmi_svd_nostop.npz"),
    )

    ppmi_base_vec = PPMISVDVectorizer(embedding_dim=64, window_size=4, min_freq=1)
    X_ppmi_base = ppmi_base_vec.fit_transform(toks_base)
    ppmi_base_vec.save(
        os.path.join(models_dir, "vocab_base.json"),
        os.path.join(models_dir, "ppmi_svd_base.npz"),
    )

    # 2. Opción B · FastText Propio (PyTorch Skip-Gram + n-gramas de caracteres)
    ft_nostop_vec = FastTextScratchVectorizer(embedding_dim=64, window_size=4, epochs=25, seed=42)
    X_ft_nostop = ft_nostop_vec.fit_transform(toks_nostop)
    ft_nostop_vec.save(
        os.path.join(models_dir, "fasttext_nostop.pt"),
        os.path.join(models_dir, "fasttext_vocab_nostop.json"),
    )

    ft_base_vec = FastTextScratchVectorizer(embedding_dim=64, window_size=4, epochs=25, seed=42)
    X_ft_base = ft_base_vec.fit_transform(toks_base)

    # 3. Opción C · Features Estructurales de la Ontología
    struct_ext = StructuralFeatureExtractor(ontology_path)
    X_struct_raw, X_struct = struct_ext.fit_transform(raw_texts, toks_base, toks_nostop)

    # 4. Combinaciones concatenadas (normalizadas L2)
    X_ppmi_struct = normalize(np.hstack([X_ppmi_nostop, X_struct]), norm="l2").astype(np.float32)
    X_ft_struct = normalize(np.hstack([X_ft_nostop, X_struct]), norm="l2").astype(np.float32)
    X_all = normalize(np.hstack([X_ppmi_nostop, X_ft_nostop, X_struct]), norm="l2").astype(np.float32)

    np.savez_compressed(
        out_npz,
        ppmi_nostop=X_ppmi_nostop,
        ppmi_base=X_ppmi_base,
        fasttext_nostop=X_ft_nostop,
        fasttext_base=X_ft_base,
        struct=X_struct,
        struct_raw=X_struct_raw,
        ppmi_struct=X_ppmi_struct,
        fasttext_struct=X_ft_struct,
        all_concat=X_all,
    )

    with open(os.path.join(models_dir, "structural_feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(struct_ext.feature_names, f, indent=2)

    print("\n=== DIMENSIONES DE REPRESENTACIONES GUARDADAS ===")
    print(f"PPMI+SVD (nostop)     : {X_ppmi_nostop.shape}")
    print(f"PPMI+SVD (base)       : {X_ppmi_base.shape}")
    print(f"FastText (nostop)     : {X_ft_nostop.shape}")
    print(f"FastText (base)       : {X_ft_base.shape}")
    print(f"Estructurales         : {X_struct.shape}")
    print(f"PPMI + Estructurales  : {X_ppmi_struct.shape}")
    print(f"FastText + Estruct.   : {X_ft_struct.shape}")
    print(f"Todas concatenadas    : {X_all.shape}")

    print("\n=== PRUEBA SEMÁNTICA (VECINOS MÁS CERCANOS) ===")
    for probe in ["hamburguesa", "papas", "sin", "cebolla"]:
        print(f"PPMI+SVD '{probe}' -> {ppmi_nostop_vec.most_similar(probe, top_n=4)}")
        print(f"FastText '{probe}' -> {ft_nostop_vec.most_similar(probe, top_n=4)}")

    # Prueba de tolerancia a error ortográfico (OOV) con FastText propio
    print(f"FastText OOV typo 'hamburgesa' -> {ft_nostop_vec.most_similar('hamburgesa', top_n=4)}")
    print(f"\nArtefactos persistidos en: {out_npz}")


if __name__ == "__main__":
    main()
