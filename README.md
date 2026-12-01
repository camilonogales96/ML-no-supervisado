# Descubrimiento de Patrones en Pedidos mediante Clustering No Supervisado

Pipeline de Machine Learning **no supervisado y 100% desde cero** (sin modelos preentrenados, sin TF-IDF, sin K-Means, sin HDBSCAN y sin RNN/LSTM/GRU) para descubrir tipos de pedidos de restaurante y detectar solicitudes atípicas (outliers).

---

## 1. Arquitectura Implementada

1. **Preprocesamiento (`src/preprocessing/text_cleaner.py`):** tokenización por reglas, normalización Unicode y numérica (`"dos" -> "2"`), singularización ligera y manejo configurable de stopwords de cortesía (preservando negaciones y modificadores).
2. **Vectorización sin TF-IDF (`src/vectorization/`):**
   * **PPMI + SVD (`ppmi_svd.py`):** co-ocurrencia ponderada $1/d$, matriz PPMI y factorización SVD en NumPy (`64D`, L2).
   * **FastText propio (`fasttext_scratch.py`):** Skip-Gram con n-gramas de caracteres (`n=3..5`) y Negative Sampling en PyTorch (`64D`, L2).
   * **Features estructurales (`structural_features.py`):** 15 descriptores de la ontología (`menu_ontology.json`).
3. **Reducción No Lineal (`src/reduction/`):**
   * **UMAP (`umap_reducer.py`):** `12D` con métrica coseno (`min_dist=0.0`) + análisis de estabilidad por semilla.
   * **Contraste profundo (`denoising_ae.py`):** Autoencoder Denoising MLP desde cero en PyTorch.
4. **Clustering y Atípicos (`src/clustering/`):**
   * **Leiden sobre grafo kNN (`leiden_knn.py`):** comunidades ponderadas por similitud coseno (`igraph` + `leidenalg`).
   * **GMM (`gmm_clusterer.py`):** mezcla gaussiana (EM) calibrada por BIC/AIC.
   * **LOF (`lof_outliers.py`):** detección de atípicos independiente (`metric='cosine'`).
5. **Evaluación y Ablación (`src/evaluation/`):** Davies-Bouldin, Calinski-Harabasz, Silhouette coseno, Modularidad, estabilidad Bootstrap (`ARI`), coherencia `NPMI` y perfilado por Log-Odds.

---

## 2. Instalación en Otro Equipo (Python 3.10 – 3.14, 64-bit)

```bash
git clone https://github.com/camilonogales96/ML-no-supervisado.git
cd ML-no-supervisado
git checkout jhoan-franklin

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Tip en Linux (para evitar descargar ~2 GB de CUDA en `torch`):**
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

---

## 3. Prueba Rápida en Vivo (Sin Re-entrenar)

Los pesos y el bundle de inferencia (`models/inference_bundle.joblib`, `models/ppmi_svd_nostop.npz`, `models/vocab_nostop.json`) ya están incluidos:

```bash
python demo.py
```

O evaluando una frase directamente:

```bash
python demo.py --text "Hola buenas tardes, quisiera 2 hamburguesas dobles sin cebolla y papas"
```

---

## 4. Re-entrenamiento Completo (Opcional)

Requiere colocar los datasets base (`train.json`, `val.json`, `test.json`, `dataset_pedidos_lote1.csv`) en `data/raw/` junto a `menu_ontology.json`:

```bash
python src/data_prep.py
python src/eda.py
python src/vectorization/run_vectorization.py
python src/clustering/run_clustering.py
python src/clustering/train_inference.py
python src/evaluation/run_evaluation.py
```
