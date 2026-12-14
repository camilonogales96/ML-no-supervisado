# Implementación Detallada de Algoritmos, Capas y Código Fuente

Este documento detalla la implementación exacta de los **3 algoritmos no supervisados** del proyecto (**DBSCAN**, **k-Means** y **Leiden + GMM + LOF**), explicando cada capa de procesamiento junto con su código fuente real y ubicación en el repositorio.

---

## 1. Modelo 1: DBSCAN (`src/dbscan_model.py` y `src/train_dbscan.py`)

### 1.1 Flujo de capas (entrenamiento e inferencia)
1. **Capa de Segmentación y Normalización:** Divide mensajes largos en cláusulas cortas separando saludos/cortesía de productos (`segmentar_en_clausulas`).
2. **Capa Vectorial (`TF-IDF`):** Convierte cada cláusula en un vector disperso de unigramas y bigramas (`TfidfVectorizer`).
3. **Capa de Vecindad Coseno (`k-Distance` y barrido `eps`):** Calcula la distancia coseno al vecino $k$-ésimo (`NearestNeighbors`) y evalúa un barrido de radios `eps` $\in [0.15, 0.75]$.
4. **Capa de Densidad (`DBSCAN`):** Agrupa cláusulas por densidad (`metric="cosine"`), identifica puntos **Core**, **Borde** y **Ruido (`-1`)**, y calcula la densidad local ($\rho_i$ = vecinos en radio `eps`).
5. **Capa de Proyección y Perfilado (`TruncatedSVD` + Catálogo + Levenshtein):** Proyecta a 2D para visualizar regiones de densidad y perfila automáticamente cada clúster como **Producto** o **Cortesía/Relleno**.

### 1.2 Código de Segmentación y Distancia de Edición (`src/dbscan_model.py`, L86–L129 y L284–L324)

```python
def normalizar_texto(texto: str) -> str:
    """Convierte a minúsculas, elimina tildes y normaliza espacios."""
    texto = texto.lower().strip()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(ch for ch in texto if unicodedata.category(ch) != "Mn")
    texto = re.sub(r"[^a-z0-9\s\-]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def distancia_levenshtein(a: str, b: str) -> int:
    """Distancia de edición (Levenshtein) entre dos cadenas."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            costo = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + costo))
        prev = curr
    return prev[-1]
```

*(Segmentación en cláusulas en `src/dbscan_model.py`, L284–L324):*

```python
def segmentar_en_clausulas(texto: str) -> List[str]:
    """Divide un mensaje largo en cláusulas cortas para agruparlas con DBSCAN."""
    bruto = texto.strip()
    if not bruto:
        return []

    trozos = re.split(r"[,;.\n!?¿¡]+", bruto)

    intermedios: List[str] = []
    for trozo in trozos:
        t = trozo.strip()
        if not t:
            continue
        sub = re.split(r"\s+(?:y|tambien|también|ademas|además)\s+", t, flags=re.IGNORECASE)
        intermedios.extend(s.strip() for s in sub if s.strip())

    patron_ordenado = sorted(PREFIJOS_CORTESIA, key=len, reverse=True)
    regex_inicio = re.compile(r"^(" + "|".join(patron_ordenado) + r")\b\s*(.*)$", re.IGNORECASE)
    regex_fin = re.compile(r"^(.*?)\s*\b(" + "|".join(patron_ordenado) + r")$", re.IGNORECASE)

    clausulas: List[str] = []
    for frag in intermedios:
        actual = frag.strip()
        for _ in range(3):
            norm = normalizar_texto(actual)
            m = regex_inicio.match(norm)
            if m and m.group(2).strip():
                clausulas.append(m.group(1).strip())
                actual = m.group(2).strip()
            else:
                break

        norm_final = normalizar_texto(actual)
        m_fin = regex_fin.match(norm_final)
        if m_fin and m_fin.group(1).strip():
            clausulas.append(m_fin.group(1).strip())
            clausulas.append(m_fin.group(2).strip())
        elif norm_final:
            clausulas.append(norm_final)

    return [c for c in clausulas if len(c) >= 2]
```

### 1.3 Código del Entrenamiento DBSCAN, k-Distance y Densidad Local (`src/dbscan_model.py`, L592–L715)

```python
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, self.ngram_max),
            sublinear_tf=True,
            min_df=2,
        )
        X = self.vectorizer.fit_transform(clausulas)
        self.corpus_vectores = X

        reportar("kdist", f"Calculando distancias coseno y curva k-distance (k={self.min_samples})...", 38.0)
        k_vecinos = min(self.min_samples, max(2, X.shape[0] - 1))
        nn = NearestNeighbors(n_neighbors=k_vecinos, metric="cosine")
        nn.fit(X)
        distancias, _ = nn.kneighbors(X)
        k_dists = np.sort(distancias[:, -1])

        indices_muestra = np.linspace(0, len(k_dists) - 1, min(80, len(k_dists)), dtype=int)
        k_distance_curve = [
            {"idx": int(i), "dist": round(float(k_dists[i]), 4)}
            for i in indices_muestra
        ]

        reportar("sweep", "Ejecutando barrido de sensibilidad del radio eps...", 52.0)
        eps_candidatos = sorted(
            set(
                [round(v, 2) for v in np.linspace(0.15, 0.75, 9)]
                + [round(self.eps, 2)]
            )
        )
        eps_sweep: List[Dict[str, Any]] = []
        svd_eval = TruncatedSVD(n_components=min(10, max(2, X.shape[1] - 1)), random_state=42)
        X_svd_eval = svd_eval.fit_transform(X)

        for idx_e, e_val in enumerate(eps_candidatos):
            tmp = DBSCAN(eps=e_val, min_samples=self.min_samples, metric="cosine")
            lbls = tmp.fit_predict(X)
            unicos = [c for c in set(lbls) if c != -1]
            n_cl = len(unicos)
            noise_pct = float(np.mean(lbls == -1)) * 100.0
            sil = None
            mask = lbls != -1
            if n_cl >= 2 and int(np.sum(mask)) > n_cl:
                try:
                    n_valid = int(np.sum(mask))
                    sample_sz = min(2000, n_valid) if n_valid > 2000 else None
                    sil = round(
                        float(
                            silhouette_score(
                                X[mask],
                                lbls[mask],
                                metric="cosine",
                                sample_size=sample_sz,
                                random_state=42,
                            )
                        ),
                        4,
                    )
                except Exception:
                    sil = None
            punto = {
                "eps": float(e_val),
                "n_clusters": int(n_cl),
                "noise_pct": round(noise_pct, 2),
                "silhouette": sil,
                "selected": bool(abs(float(e_val) - self.eps) < 1e-6),
            }
            eps_sweep.append(punto)

        reportar("dbscan", f"Ajustando DBSCAN final (eps={self.eps}, min_samples={self.min_samples}, metric='cosine')...", 78.0)
        self.dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric="cosine")
        labels = self.dbscan.fit_predict(X)

        self.core_indices = np.asarray(self.dbscan.core_sample_indices_, dtype=int)
        self.core_vectores = X[self.core_indices] if len(self.core_indices) > 0 else None
        self.core_labels = labels[self.core_indices] if len(self.core_indices) > 0 else np.array([], dtype=int)

        nn_radius = NearestNeighbors(radius=self.eps, metric="cosine")
        nn_radius.fit(X)
        neigh_lists = nn_radius.radius_neighbors(X, return_distance=False)
        local_densities = np.array([len(lst) for lst in neigh_lists], dtype=int)
```

### 1.4 Inferencia por Distancia al Núcleo Más Cercano (`src/dbscan_model.py`, L935–L953)
Para cláusulas nuevas no vistas durante el entrenamiento, DBSCAN busca la distancia coseno mínima contra `self.core_vectores`; si cae dentro de `eps`, hereda ese clúster (`core` o `borde`), de lo contrario se clasifica como ruido (`-1`):

```python
    def _asignar_cluster_nuevo(self, clausula_norm: str) -> Tuple[int, float, str]:
        """Asigna una cláusula nueva al clúster DBSCAN del punto núcleo más cercano."""
        if self.vectorizer is None or self.core_vectores is None or len(self.core_labels) == 0:
            return -1, 1.0, "ruido"

        vec = self.vectorizer.transform([clausula_norm])
        if vec.nnz == 0:
            return -1, 1.0, "ruido"

        dists = cosine_distances(vec, self.core_vectores)[0]
        idx_min = int(np.argmin(dists))
        min_dist = float(dists[idx_min])

        if min_dist <= self.eps:
            cid = int(self.core_labels[idx_min])
            tipo = "core" if min_dist <= (self.eps * 0.5) else "borde"
            return cid, round(min_dist, 4), tipo

        return -1, round(min_dist, 4), "ruido"
```

Además, `procesar_mensaje()` (`L955–L1076`) combina esa asignación con `_buscar_producto_en_clausula()` (coincidencia exacta, singularización `_singularizar_frase` y Levenshtein multipalabra) y `_extraer_cantidad_y_unidad()` (`doble`, `triple`, `media docena`, `porcion`, `orden`, etc.).

---

## 2. Modelo 2: k-Means (`src/kmeans_model.py` y `src/kmeans_service.py`)

### 2.1 Flujo de capas
1. **Capa de Limpieza (`load_and_clean_dataset`):** Carga `dataset_pedidos_lote1.csv` (respaldo `train.json`, `val.json`, `test.json`), elimina nulos/duplicados y aísla solo la columna `texto`.
2. **Capa Vectorial (`TF-IDF`):** Vectoriza mensajes completos (`ngram_range=(1, 2)`, `max_features=5000`, `stop_words=SPANISH_FILLER_STOPWORDS`).
3. **Capa de Clustering (`KMeans`):** Evalúa $k \in \{3, 4, 5, 6\}$ con `n_init=10`, eligiendo automáticamente el mejor $k$ según `silhouette_score` (registrando también `inertia`).
4. **Capa de Proyección 3D (`TruncatedSVD`):** Reduce a 3 dimensiones (`coords_3d`, `centroids_3d`) para el scatter 3D interactivo y calcula la similitud coseno al centroide.
5. **Capa de Extracción (`DirectOrderExtractor`):** Estructura cantidades, multiplicadores, unidades, productos y modificadores.

### 2.2 Código del Pipeline k-Means (`src/kmeans_model.py`, L280–L345 y L394–L435)

```python
def train_unsupervised_pipeline(texts: List[str]) -> UnsupervisedArtifacts:
    """
    Entrena el pipeline no supervisado estrictamente sobre `texts` (sin usar
    etiquetas ni columnas auxiliares).
    """
    if len(texts) < 4:
        raise ValueError(
            f"Se requieren al menos 4 registros válidos de texto para evaluar k=3..6 (actual: {len(texts)})."
        )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        stop_words=SPANISH_FILLER_STOPWORDS,
        min_df=1,
        max_features=5000,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = np.array(vectorizer.get_feature_names_out())

    eval_metrics: List[Dict[str, Any]] = []
    kmeans_models: Dict[int, KMeans] = {}
    for k in K_CANDIDATES:
        if k >= len(texts):
            continue
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_k = km.fit_predict(tfidf_matrix)
        sil = float(silhouette_score(tfidf_matrix, labels_k))
        inertia = float(km.inertia_)
        kmeans_models[k] = km
        eval_metrics.append({
            "k": int(k),
            "silhouette": sil,
            "inertia": inertia,
        })

    if not eval_metrics:
        raise ValueError("No se pudo evaluar ningún valor de k válido para el tamaño del dataset.")

    best_entry = max(eval_metrics, key=lambda item: (item["silhouette"], -item["k"]))
    best_k = int(best_entry["k"])
    best_silhouette = float(best_entry["silhouette"])
    best_inertia = float(best_entry["inertia"])
    best_kmeans = kmeans_models[best_k]
    labels = best_kmeans.labels_.copy()

    n_features = tfidf_matrix.shape[1]
    n_comp = min(3, n_features, max(1, len(texts) - 1))
    svd_model = TruncatedSVD(n_components=n_comp, random_state=42)
    coords_raw = svd_model.fit_transform(tfidf_matrix)
    centroids_raw = svd_model.transform(best_kmeans.cluster_centers_)
```

Inferencia de un mensaje nuevo en `analyze_message_unsupervised()` (`L394–L435`):

```python
def analyze_message_unsupervised(
    message: str,
    artifacts: UnsupervisedArtifacts,
    top_n_examples: int = 5,
) -> Dict[str, Any]:
    """Predice clúster k-Means, términos activos y vecinos similares para un texto."""
    cleaned = message.strip()
    vec = artifacts.vectorizer.transform([cleaned])
    best_km = artifacts.kmeans_models[artifacts.best_k]
    cluster_id = int(best_km.predict(vec)[0])
    centroid_sims = cosine_similarity(vec, best_km.cluster_centers_)[0]
    assigned_sim = float(centroid_sims[cluster_id])

    feature_names = np.array(artifacts.vectorizer.get_feature_names_out())
    row_coo = vec.tocoo()
    matched_pairs = sorted(
        [(str(feature_names[col]), float(val)) for col, val in zip(row_coo.col, row_coo.data)],
        key=lambda x: x[1],
        reverse=True,
    )

    same_cluster_idx = np.where(artifacts.labels == cluster_id)[0]
    similar_examples: List[Dict[str, Any]] = []
    if len(same_cluster_idx) > 0:
        sub_sims = cosine_similarity(vec, artifacts.tfidf_matrix[same_cluster_idx])[0]
        order = sub_sims.argsort()[::-1]
        for pos in order[:top_n_examples]:
            orig_idx = int(same_cluster_idx[pos])
            similar_examples.append({
                "idx": orig_idx,
                "similitud": float(sub_sims[pos]),
                "texto": artifacts.texts[orig_idx],
            })

    return {
        "cluster": cluster_id,
        "etiqueta": artifacts.cluster_labels[cluster_id],
        "similitud_centroide": assigned_sim,
        "top_terminos_cluster": artifacts.cluster_top_terms[cluster_id],
        "terminos_mensaje": [t for t, _ in matched_pairs[:8]],
        "ejemplos_similares": similar_examples,
    }
```

---

## 3. Modelo 3: Leiden + GMM + LOF + UMAP + DAE (`jhoan-franklin`)

Este pipeline está modularizado en 4 paquetes bajo `src/` y conectado a la interfaz mediante `src/leiden_service.py`.

### 3.1 Capa de Vectorización Híbrida (`src/vectorization/`)

#### A) PPMI + SVD (`src/vectorization/ppmi_svd.py`, L38–L95)
Construye una matriz de co-ocurrencia por ventana deslizante (`window_size=4`, ponderado por `1 / dist`), calcula **PPMI** ($\max(0, \log_2 \frac{P(w, c)}{P(w)P(c)})$) y factoriza con `np.linalg.svd` a `embedding_dim=64`:

```python
        row_sums = cooc.sum(axis=1, keepdims=True)
        col_sums = cooc.sum(axis=0, keepdims=True)

        denom = row_sums @ col_sums
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log2((cooc * total_cooc) / np.where(denom > 0, denom, 1.0))
        pmi = np.where((cooc > 0) & (denom > 0), pmi, 0.0)
        self.ppmi_matrix = np.maximum(0.0, pmi)

        u, s, _ = np.linalg.svd(self.ppmi_matrix, full_matrices=False)
        k = min(self.embedding_dim, u.shape[1])
        u_k = u[:, :k]
        s_k = np.power(np.maximum(s[:k], 0.0), self.svd_power)
        emb = u_k * s_k

        self.word_embeddings = normalize(emb, norm="l2").astype(np.float32)
```

#### B) FastText desde cero en PyTorch (`src/vectorization/fasttext_scratch.py`, L35–L84)
Modelo **Skip-Gram con subpalabras** (n-gramas de caracteres con *hashing*) y *Negative Sampling*:

```python
class FastTextSkipGramModel(nn.Module):
    """Arquitectura Skip-Gram con representación de palabra + subpalabras (n-gramas)."""

    def __init__(self, vocab_size: int, num_buckets: int, embedding_dim: int):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, embedding_dim)
        self.subword_emb = nn.Embedding(num_buckets, embedding_dim)
        self.ctx_emb = nn.Embedding(vocab_size, embedding_dim)

        init_range = 0.5 / embedding_dim
        nn.init.uniform_(self.word_emb.weight, -init_range, init_range)
        nn.init.uniform_(self.subword_emb.weight, -init_range, init_range)
        nn.init.zeros_(self.ctx_emb.weight)

    def encode_center(self, word_ids: torch.Tensor, subword_ids: torch.Tensor, subword_mask: torch.Tensor) -> torch.Tensor:
        sw_vecs = self.subword_emb(subword_ids) * subword_mask.unsqueeze(-1)
        sw_sum = sw_vecs.sum(dim=1)
        counts = subword_mask.sum(dim=1, keepdim=True)

        valid_word = word_ids >= 0
        safe_word_ids = torch.clamp(word_ids, min=0)
        w_vec = self.word_emb(safe_word_ids) * valid_word.unsqueeze(-1).float()
        counts = counts + valid_word.unsqueeze(-1).float()

        return (w_vec + sw_sum) / torch.clamp(counts, min=1.0)

    def forward(
        self,
        center_word_ids: torch.Tensor,
        center_subwords: torch.Tensor,
        center_mask: torch.Tensor,
        pos_ctx_ids: torch.Tensor,
        neg_ctx_ids: torch.Tensor,
    ) -> torch.Tensor:
        v_center = self.encode_center(center_word_ids, center_subwords, center_mask)
        v_pos = self.ctx_emb(pos_ctx_ids)
        v_neg = self.ctx_emb(neg_ctx_ids)

        pos_score = torch.sum(v_center * v_pos, dim=-1)
        pos_loss = F.logsigmoid(pos_score)

        neg_score = torch.bmm(v_neg, v_center.unsqueeze(-1)).squeeze(-1)
        neg_loss = torch.sum(F.logsigmoid(-neg_score), dim=-1)

        return -torch.mean(pos_loss + neg_loss)
```

#### C) Características Estructurales (`src/vectorization/structural_features.py`, L110–L175)
Extrae **15 señales numéricas** de dominio por pedido (`n_base`, `n_nostop`, `ratio_cortesia`, `n_hamb`, `n_acomp`, `n_beb`, `n_prod`, `n_cant`, `sum_cant`, `n_exc`, `n_add`, `n_sust`, `n_ing`, `ratio_oov`, `has_q`), las escala con `StandardScaler` y las normaliza L2 antes de concatenarlas con `PPMI+SVD`.

---

### 3.2 Capa de Reducción Dimensional (`src/reduction/`)

#### A) UMAP (`src/reduction/umap_reducer.py`, L16–L33)
```python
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
```

#### B) Denoising Autoencoder (`src/reduction/denoising_ae.py`, L15–L90)
Red neuronal simétrica (`input_dim → 64 → 32 → 12 → 32 → 64 → input_dim`) con `LayerNorm`, `GELU`, `Dropout(0.2)`, ruido gaussiano (`noise_std=0.08`) y pérdida `MSELoss` entrenada con `Adam`:

```python
class DenoisingAutoencoder(nn.Module):
    """Autoencoder Denoising simétrico con activaciones GELU y LayerNorm."""

    def __init__(self, input_dim: int, latent_dim: int = 12, dropout: float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.GELU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor, noise_std: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and noise_std > 0:
            corrupted = self.dropout(x + torch.randn_like(x) * noise_std)
        else:
            corrupted = x
        z = self.encoder(corrupted)
        x_hat = self.decoder(z)
        return z, x_hat
```

---

### 3.3 Capa de Clustering y Anomalías (`src/clustering/`)

#### A) Grafo $k$-NN + Comunidades Leiden (`src/clustering/leiden_knn.py`, L13–L91)
```python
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
```

#### B) Gaussian Mixture Models (`src/clustering/gmm_clusterer.py`, L12–L50)
```python
def fit_gmm(
    X: np.ndarray,
    n_components: int,
    covariance_type: str = "full",
    n_init: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        n_init=n_init,
        reg_covar=1e-5,
        random_state=random_state,
    )
    labels = gmm.fit_predict(X).astype(np.int32)
    probs = gmm.predict_proba(X).astype(np.float32)
    return {
        "n_components": n_components,
        "labels": labels,
        "probs": probs,
        "bic": round(float(gmm.bic(X)), 2),
        "aic": round(float(gmm.aic(X)), 2),
        "converged": bool(gmm.converged_),
    }
```

#### C) Local Outlier Factor (`src/clustering/lof_outliers.py`, L12–L35)
```python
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
    anomaly_scores = (-lof.negative_outlier_factor_).astype(np.float32)

    return {
        "is_outlier": is_outlier,
        "n_outliers": int(is_outlier.sum()),
        "outlier_pct": round(float(is_outlier.mean() * 100.0), 2),
        "anomaly_scores": anomaly_scores,
        "n_neighbors": n_neighbors,
        "contamination": contamination,
    }
```

### 3.4 Inferencia en Línea y Comanda en `LeidenService.analyze` (`src/leiden_service.py`, L213–L267)

```python
        tokens_base = tokenize_and_clean(text, remove_stopwords=False)
        tokens_nostop = tokenize_and_clean(text, remove_stopwords=True)
        ppmi = self._ppmi_vectorizer.transform([tokens_nostop])
        raw_struct, scaled_struct = self._structural_extractor.transform(
            [text], [tokens_base], [tokens_nostop]
        )
        combined = normalize(np.hstack([ppmi, scaled_struct]), norm="l2").astype(np.float32)
        similarities = cosine_similarity(combined, self._corpus_vectors)[0]
        order = np.argsort(-similarities)

        umap_emb = getattr(self._bundle.get("umap_model"), "embedding_", None)
        if umap_emb is not None and len(umap_emb) == len(self._corpus_vectors):
            top_k = order[: min(15, len(order))]
            weights = np.clip(similarities[top_k], 1e-6, None).astype(np.float32)
            weights = weights / np.sum(weights)
            projected = normalize(
                np.sum(umap_emb[top_k] * weights[:, None], axis=0, keepdims=True),
                norm="l2",
            ).astype(np.float32)
        else:
            projected = normalize(
                self._bundle["umap_model"].transform(combined), norm="l2"
            ).astype(np.float32)

        probabilities = self._bundle["gmm_model"].predict_proba(projected)[0]
        gmm_order = np.argsort(-probabilities)
        lof_prediction = int(self._bundle["lof_model"].predict(combined)[0])
        lof_score = float(-self._bundle["lof_model"].score_samples(combined)[0])
        ...
        extracted = self._order_extractor.extract(text)
```

---

## 4. Capa Web e Integración Comparativa (`src/web_ui.py` y `src/ui/index.html`)

- **Servidor HTTP Python puro:** `create_handler()` y `launch_web_ui()` (`src/web_ui.py`, L370–L617) levantan `ThreadingHTTPServer` exponiendo los 3 servicios (`DBSCANService`, `KMeansService`, `LeidenService`).
- **Comparativa unificada:** `build_comparison_payload()` (`src/web_ui.py`, L243–L367) consolida `Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`, `clústeres`, `% de ruido/outliers` y métricas propias de los 3 modelos para `GET /api/comparison`, mientras `POST /api/compare/predict` ejecuta los 3 modelos sobre un mismo mensaje.
- **Visualización:** `src/ui/index.html` organiza las 4 pestañas principales (**1. DBSCAN**, **2. k-Means**, **3. Leiden**, **4. Comparativa**), con los grafos animados por capas (`renderCircularGraph`), el mapa 2D de agrupaciones por densidad de DBSCAN (`renderDensityClusterScatter`), el canvas 3D rotable de k-Means (`drawKMeansScatter`) y la proyección UMAP 2D + ablación de Leiden (`drawLeidenUmap`).
