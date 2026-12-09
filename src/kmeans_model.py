"""Core k-Means clustering and direct-order extraction logic."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT
DATA_DIR = PROJECT_ROOT / "data" / "dataset"
CSV_PATH = DATA_DIR / "dataset_pedidos_lote1.csv"
FALLBACK_JSON_FILES = ("train.json", "val.json", "test.json")
ONTOLOGY_PATH = PROJECT_ROOT / "data" / "menu_ontology.json"

K_CANDIDATES = (3, 4, 5, 6)

SPANISH_FILLER_STOPWORDS = [
    "de", "la", "el", "los", "las", "y", "o", "a", "en", "por", "para",
    "me", "te", "se", "su", "mi", "tu", "lo", "le", "les", "nos", "que",
    "qué", "es", "son", "al", "del", "con", "un", "una", "unos", "unas",
    "hola", "buenas", "buenos", "buen", "dias", "días", "tardes", "noches",
    "gracias", "favor", "porfa", "xfa", "dale", "nomas", "nomás", "pues",
    "este", "eh", "oiga", "oye", "che", "disculpe", "disculpa", "quisiera",
    "quiero", "dame", "ponme", "mandame", "mándame", "regalame", "regálame",
    "necesito", "gustaria", "gustaría", "podria", "podría", "tambien", "también",
    "ademas", "además", "si", "fuera", "posible", "sea", "atencion", "atención",
    "muchas", "antemano", "solo", "saludo", "saludos",
]

CLUSTER_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
]

def normalize_text(text: str) -> str:
    """Normaliza texto en minúsculas sin tildes ni espacios redundantes."""
    lowered = str(text).strip().lower()
    decomposed = unicodedata.normalize("NFD", lowered)
    without_accents = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return re.sub(r"\s+", " ", without_accents).strip()

@dataclass
class DatasetBundle:
    """Contiene el DataFrame limpio y estadísticas de carga."""

    source_name: str
    df_clean: pd.DataFrame
    texts_only: List[str]
    total_loaded: int
    null_or_empty_removed: int
    duplicates_removed: int
    valid_count: int

@dataclass
class UnsupervisedArtifacts:
    """Artefactos resultantes exclusivamente del pipeline no supervisado sobre `texto`."""

    texts: List[str]
    vectorizer: TfidfVectorizer
    tfidf_matrix: Any
    svd_model: TruncatedSVD
    coords_3d: np.ndarray
    kmeans_models: Dict[int, KMeans]
    eval_metrics: List[Dict[str, Any]]
    best_k: int
    best_silhouette: float
    best_inertia: float
    labels: np.ndarray
    centroids_3d: np.ndarray
    sim_to_centroid: np.ndarray
    cluster_top_terms: Dict[int, List[str]]
    cluster_labels: Dict[int, str]
    cluster_distribution: List[Dict[str, Any]]
    comparison_sample_size: int
    comparison_results: List[Dict[str, Any]]
    trained_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

def load_and_clean_dataset() -> DatasetBundle:
    """
    Carga data/dataset/dataset_pedidos_lote1.csv (UTF-8), con respaldo a
    train.json, val.json y test.json si el CSV no existe.
    Limpia nulos/vacíos y duplicados en `texto`.
    """
    if CSV_PATH.exists():
        df_raw = pd.read_csv(CSV_PATH, encoding="utf-8")
        source_name = str(CSV_PATH.relative_to(BASE_DIR))
    else:
        records: List[Dict[str, Any]] = []
        loaded_files: List[str] = []
        for fname in FALLBACK_JSON_FILES:
            fpath = DATA_DIR / fname
            if fpath.exists():
                with open(fpath, "r", encoding="utf-8") as fh:
                    items = json.load(fh)
                split_name = fname.replace(".json", "")
                for idx, item in enumerate(items):
                    row = dict(item)
                    row.setdefault("split", split_name)
                    row.setdefault("id", f"{split_name}_{idx + 1:05d}")
                    if "comanda_final" not in row and "comanda" in row:
                        row["comanda_final"] = row["comanda"]
                    records.append(row)
                loaded_files.append(fname)
        if not records:
            raise FileNotFoundError(
                f"No se encontró {CSV_PATH} ni archivos JSON de respaldo en {DATA_DIR}."
            )
        df_raw = pd.DataFrame(records)
        source_name = "Respaldo JSON (" + ", ".join(loaded_files) + ")"

    if "texto" not in df_raw.columns:
        raise ValueError("El dataset cargado no contiene la columna obligatoria 'texto'.")

    total_loaded = len(df_raw)
    df_work = df_raw.copy()

    # Asegurar columna id legible
    if "id" not in df_work.columns:
        df_work["id"] = [f"reg_{i + 1:05d}" for i in range(len(df_work))]

    # Limpieza estricta de nulos y vacíos sobre `texto`
    is_na = df_work["texto"].isna()
    df_work["texto"] = df_work["texto"].fillna("").astype(str).str.strip()
    valid_mask = (~is_na) & (df_work["texto"] != "")
    null_or_empty_removed = int((~valid_mask).sum())
    df_non_empty = df_work.loc[valid_mask].copy()

    # Eliminación de duplicados en `texto` (comparando versión limpia)
    df_non_empty["_texto_dedup_key"] = df_non_empty["texto"].str.replace(r"\s+", " ", regex=True).str.strip()
    before_dedup = len(df_non_empty)
    df_clean = df_non_empty.drop_duplicates(subset=["_texto_dedup_key"], keep="first").copy()
    df_clean.drop(columns=["_texto_dedup_key"], inplace=True)
    df_clean.reset_index(drop=True, inplace=True)
    duplicates_removed = int(before_dedup - len(df_clean))

    # Extraer únicamente `texto` como lista pura para el pipeline no supervisado
    texts_only: List[str] = df_clean["texto"].tolist()

    return DatasetBundle(
        source_name=source_name,
        df_clean=df_clean,
        texts_only=texts_only,
        total_loaded=total_loaded,
        null_or_empty_removed=null_or_empty_removed,
        duplicates_removed=duplicates_removed,
        valid_count=len(df_clean),
    )

def _build_interpretive_label(cluster_id: int, top_terms: List[str]) -> str:
    """Construye una etiqueta interpretativa usando exclusivamente términos TF-IDF."""
    if not top_terms:
        return f"Grupo {cluster_id}"
    # Priorizar términos informativos y evitar repetición exacta de unigrama dentro de bigrama
    selected: List[str] = []
    for term in top_terms:
        if len(selected) >= 3:
            break
        if any(term in prev or prev in term for prev in selected):
            continue
        selected.append(term)
    if not selected:
        selected = top_terms[:3]
    joined = " / ".join(selected)
    return f"Grupo {cluster_id}: {joined}"

def _run_model_comparison(
    tfidf_matrix: Any,
    kmeans_labels: np.ndarray,
    best_k: int,
    max_sample: int = 500,
) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Compara k-Means con AgglomerativeClustering y DBSCAN sobre una muestra
    (hasta 500 registros) usando únicamente la matriz TF-IDF derivada de `texto`.
    """
    n_total = tfidf_matrix.shape[0]
    sample_n = min(n_total, max_sample)
    if n_total > max_sample:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(n_total, size=sample_n, replace=False))
        X_sub = tfidf_matrix[idx]
        km_sub_labels = kmeans_labels[idx]
    else:
        X_sub = tfidf_matrix
        km_sub_labels = kmeans_labels

    X_dense = X_sub.toarray()
    results: List[Dict[str, Any]] = []

    def _safe_silhouette(X_mat: Any, lbls: np.ndarray) -> Optional[float]:
        unique_lbls = set(lbls.tolist())
        if len(unique_lbls) < 2 or len(unique_lbls) >= len(lbls):
            return None
        return float(silhouette_score(X_mat, lbls))

    # 1. k-Means (referencia en la misma muestra)
    km_sil = _safe_silhouette(X_sub, km_sub_labels)
    results.append({
        "modelo": f"k-Means (k={best_k})",
        "clusters": int(len(set(km_sub_labels.tolist()))),
        "ruido": 0,
        "silueta": km_sil,
        "ari_vs_kmeans": 1.0,
        "nota": "Modelo principal seleccionado por silueta",
    })

    # 2. AgglomerativeClustering
    if sample_n >= 3:
        n_agg = min(best_k, sample_n - 1)
        agg = AgglomerativeClustering(n_clusters=n_agg, linkage="ward")
        agg_labels = agg.fit_predict(X_dense)
        agg_sil = _safe_silhouette(X_sub, agg_labels)
        agg_ari = float(adjusted_rand_score(km_sub_labels, agg_labels))
        results.append({
            "modelo": f"Agglomerative (k={n_agg})",
            "clusters": int(len(set(agg_labels.tolist()))),
            "ruido": 0,
            "silueta": agg_sil,
            "ari_vs_kmeans": agg_ari,
            "nota": "Enlace Ward sobre TF-IDF",
        })

    # 3. DBSCAN con distancia coseno
    min_samp = 2 if sample_n < 120 else 4
    best_db_labels = None
    best_db_eps = 0.78
    best_db_score = -2.0
    for eps_try in (0.72, 0.78, 0.82, 0.85):
        db = DBSCAN(eps=eps_try, min_samples=min_samp, metric="cosine")
        lbl_try = db.fit_predict(X_sub)
        valid_mask = lbl_try != -1
        n_clusters_try = len(set(lbl_try.tolist()) - {-1})
        if n_clusters_try >= 2 and valid_mask.sum() > n_clusters_try:
            sil_try = float(silhouette_score(X_sub[valid_mask], lbl_try[valid_mask]))
            # Preferir configuraciones con buena silueta y cobertura razonable
            coverage = float(valid_mask.mean())
            combined = sil_try + 0.1 * coverage
            if combined > best_db_score:
                best_db_score = combined
                best_db_labels = lbl_try
                best_db_eps = eps_try

    if best_db_labels is None:
        db = DBSCAN(eps=best_db_eps, min_samples=min_samp, metric="cosine")
        best_db_labels = db.fit_predict(X_sub)

    n_noise = int((best_db_labels == -1).sum())
    n_db_clusters = int(len(set(best_db_labels.tolist()) - {-1}))
    valid_mask = best_db_labels != -1
    if n_db_clusters >= 2 and valid_mask.sum() > n_db_clusters:
        db_sil: Optional[float] = float(
            silhouette_score(X_sub[valid_mask], best_db_labels[valid_mask])
        )
    else:
        db_sil = None
    db_ari = float(adjusted_rand_score(km_sub_labels, best_db_labels))
    results.append({
        "modelo": f"DBSCAN (cos, eps={best_db_eps:.2f})",
        "clusters": n_db_clusters,
        "ruido": n_noise,
        "silueta": db_sil,
        "ari_vs_kmeans": db_ari,
        "nota": f"min_samples={min_samp}; silueta calculada sin ruido",
    })

    return sample_n, results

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

    # Evaluar k = 3, 4, 5, 6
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

    # Seleccionar mejor k por mayor coeficiente de silueta
    best_entry = max(eval_metrics, key=lambda item: (item["silhouette"], -item["k"]))
    best_k = int(best_entry["k"])
    best_silhouette = float(best_entry["silhouette"])
    best_inertia = float(best_entry["inertia"])
    best_kmeans = kmeans_models[best_k]
    labels = best_kmeans.labels_.copy()

    # Reducción dimensional a 3 componentes con TruncatedSVD
    n_features = tfidf_matrix.shape[1]
    n_comp = min(3, n_features, max(1, len(texts) - 1))
    svd_model = TruncatedSVD(n_components=n_comp, random_state=42)
    coords_raw = svd_model.fit_transform(tfidf_matrix)
    centroids_raw = svd_model.transform(best_kmeans.cluster_centers_)

    if n_comp < 3:
        coords_3d = np.zeros((coords_raw.shape[0], 3), dtype=float)
        coords_3d[:, :n_comp] = coords_raw
        centroids_3d = np.zeros((centroids_raw.shape[0], 3), dtype=float)
        centroids_3d[:, :n_comp] = centroids_raw
    else:
        coords_3d = coords_raw
        centroids_3d = centroids_raw

    # Similitud coseno de cada documento con su centroide asignado
    sims_all = cosine_similarity(tfidf_matrix, best_kmeans.cluster_centers_)
    sim_to_centroid = np.array([float(sims_all[i, labels[i]]) for i in range(len(texts))])

    # Términos top TF-IDF y etiquetas interpretativas por clúster
    cluster_top_terms: Dict[int, List[str]] = {}
    cluster_labels: Dict[int, str] = {}
    cluster_distribution: List[Dict[str, Any]] = []
    total_docs = len(texts)

    for c in range(best_k):
        center_vec = best_kmeans.cluster_centers_[c]
        top_idx = center_vec.argsort()[::-1][:8]
        top_terms = [str(feature_names[i]) for i in top_idx if center_vec[i] > 0]
        cluster_top_terms[c] = top_terms
        cluster_labels[c] = _build_interpretive_label(c, top_terms)
        count_c = int((labels == c).sum())
        pct_c = (count_c / total_docs) * 100.0
        cluster_distribution.append({
            "cluster": int(c),
            "etiqueta": cluster_labels[c],
            "cantidad": count_c,
            "porcentaje": round(pct_c, 2),
            "top_terminos": top_terms,
            "centroide_3d": [round(float(v), 6) for v in centroids_3d[c]],
        })

    sample_n, comparison_results = _run_model_comparison(
        tfidf_matrix=tfidf_matrix,
        kmeans_labels=labels,
        best_k=best_k,
        max_sample=500,
    )

    return UnsupervisedArtifacts(
        texts=texts,
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
        svd_model=svd_model,
        coords_3d=coords_3d,
        kmeans_models=kmeans_models,
        eval_metrics=eval_metrics,
        best_k=best_k,
        best_silhouette=best_silhouette,
        best_inertia=best_inertia,
        labels=labels,
        centroids_3d=centroids_3d,
        sim_to_centroid=sim_to_centroid,
        cluster_top_terms=cluster_top_terms,
        cluster_labels=cluster_labels,
        cluster_distribution=cluster_distribution,
        comparison_sample_size=sample_n,
        comparison_results=comparison_results,
    )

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

    # Ejemplos similares dentro del mismo clúster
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

class DirectOrderExtractor:
    """
    Extractor directo de pedidos basado en reglas y menú (complementario e
    independiente del clustering no supervisado k-Means).
    """

    DEFAULT_NUMBER_WORDS: Dict[str, int] = {
        "un": 1, "uno": 1, "una": 1,
        "dos": 2, "par": 2, "doble": 2,
        "tres": 3, "triple": 3,
        "cuatro": 4, "cuadruple": 4,
        "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
        "once": 11, "doce": 12, "docena": 12,
    }

    UNIT_CANONICAL_MAP: Dict[str, str] = {
        "porcion": "porcion", "porciones": "porcion",
        "orden": "orden", "ordenes": "orden",
        "vaso": "vaso", "vasos": "vaso",
        "lata": "lata", "latas": "lata",
        "botella": "botella", "botellas": "botella",
        "combo": "combo", "combos": "combo",
        "caja": "caja", "cajas": "caja",
        "pieza": "pieza", "piezas": "pieza",
    }

    DEFAULT_UNITS: List[str] = [
        "porcion", "porciones", "orden", "ordenes",
        "vaso", "vasos", "lata", "latas", "botella", "botellas",
        "combo", "combos", "caja", "cajas", "pieza", "piezas",
    ]

    # Catálogo base + sinónimos coloquiales/regionales observados en el dominio
    BUILTIN_PRODUCTS: Dict[str, List[str]] = {
        "Hamburguesa Doble": [
            "hamburguesa doble", "hamburguesas dobles", "hamburgesa doble", "hamburgesas dobles",
            "doble burger", "burger doble", "hamburguesa con doble carne", "doble carne",
        ],
        "Hamburguesa Especial": [
            "hamburguesa especial", "hamburguesas especiales", "hamburgesa especial", "hamburgesas especiales",
            "burger especial", "la especial", "hamburguesa completa",
        ],
        "Cheeseburger": [
            "cheeseburger", "cheeseburgers", "hamburguesa con queso",
            "hamburguesa de queso", "hamburguesas con queso", "hamburguesas de queso",
            "burger con queso",
        ],
        "Hamburguesa Simple": [
            "hamburguesa simple", "hamburguesas simples", "hamburguesa clasica",
            "hamburguesita", "hamburguesitas", "hamburguesa", "hamburguesas",
            "hamburgesa", "hamburgesas", "burger", "burgers",
        ],
        "Pizza Pepperoni": [
            "pizza pepperoni", "pizzas pepperoni", "pizza de pepperoni", "pepperoni",
        ],
        "Pizza Margarita": [
            "pizza margarita", "pizzas margarita", "pizza margarta", "margarita",
        ],
        "Alitas": [
            "alitas de pollo", "alitas", "wings", "alas",
        ],
        "Papas Rústicas": [
            "papas rusticas", "patatas rusticas", "papas al horno", "papas especiadas",
        ],
        "Papas Fritas": [
            "papas fritas", "patatas fritas", "papas regulares",
            "papas", "patatas", "papitas",
        ],
        "Aros de Cebolla": [
            "aros de cebolla", "anillos de cebolla", "aros",
        ],
        "Nuggets de Pollo": [
            "nuggets de pollo", "nuggets", "trocitos de pollo",
        ],
        "Coca-Cola 500ml": [
            "coca cola", "coca-cola", "coca zero", "coca light",
            "coca", "cocas", "gaseosa negra", "gaseosas negras",
        ],
        "Fanta 500ml": [
            "fanta naranja", "refresco de naranja", "fanta", "fantas",
        ],
        "Sprite": [
            "refresco lima limon", "sprite", "sprites",
        ],
        "Agua 500ml": [
            "agua mineral", "agua sin gas", "agua con gas", "botella de agua",
            "agua", "aguas", "aguita", "aguitas",
        ],
        "Cerveza": [
            "lata de cerveza", "cerveza", "cervezas", "cervesa", "cervesas",
            "birra", "birras", "chela", "chelas",
        ],
        "Brownie": [
            "brownie", "brownies",
        ],
        "Helado": [
            "helado", "helados",
        ],
    }

    DEFAULT_EXCLUSION_MARKERS = [
        "sin nada de", "no le pongas", "no poner", "nada de",
        "quitale", "quitar", "pero sin", "cero", "sin", "menos",
    ]
    DEFAULT_ADDITION_MARKERS = [
        "con extra", "adicional de", "agregale", "extra", "con", "doble", "mas",
    ]
    DEFAULT_MODIFICATION_PHRASES = [
        "bien cocida", "bien cocido", "termino medio", "poco cocida",
        "heladita", "heladitas", "bien fria", "bien frias", "al tiempo",
        "poco picante",
    ]
    DEFAULT_INGREDIENTS = [
        "cebolla caramelizada", "queso cheddar", "salsa picante", "salsa barbacoa",
        "cebolla", "tomate", "lechuga", "pepinillos", "queso", "tocino",
        "bacon", "huevo frito", "huevo", "mayonesa", "ketchup", "mostaza",
        "picante", "bbq", "hielo", "sal",
    ]

    def __init__(self, ontology_path: Path = ONTOLOGY_PATH) -> None:
        self.number_words: Dict[str, int] = dict(self.DEFAULT_NUMBER_WORDS)
        self.units: List[str] = list(self.DEFAULT_UNITS)
        self.exclusion_markers: List[str] = list(self.DEFAULT_EXCLUSION_MARKERS)
        self.addition_markers: List[str] = list(self.DEFAULT_ADDITION_MARKERS)
        self.ingredients: List[str] = list(self.DEFAULT_INGREDIENTS)
        self.synonym_to_canonical: Dict[str, str] = {}

        for canonical, syns in self.BUILTIN_PRODUCTS.items():
            for syn in syns:
                self.synonym_to_canonical[normalize_text(syn)] = canonical

        if ontology_path.exists():
            try:
                with open(ontology_path, "r", encoding="utf-8") as fh:
                    onto = json.load(fh)
                for cat_items in onto.get("categorias", {}).values():
                    for prod in cat_items:
                        nombre = prod.get("nombre", "").strip()
                        if not nombre:
                            continue
                        # Mapear al nombre canónico estándar cuando corresponda
                        if nombre == "Coca Cola":
                            nombre = "Coca-Cola 500ml"
                        elif nombre == "Fanta":
                            nombre = "Fanta 500ml"
                        elif nombre == "Agua Mineral":
                            nombre = "Agua 500ml"
                        for syn in prod.get("sinonimos", []):
                            s_norm = normalize_text(syn)
                            # Evitar que "porcion de papas" eclipse la detección de unidad + producto
                            if s_norm.startswith("porcion de "):
                                continue
                            self.synonym_to_canonical.setdefault(s_norm, nombre)
                for k_word, val in onto.get("cantidades_lexicas", {}).items():
                    if str(k_word).isalpha():
                        self.number_words[normalize_text(k_word)] = int(val)
                for u in onto.get("unidades", []):
                    u_norm = normalize_text(u)
                    if u_norm not in self.units:
                        self.units.append(u_norm)
                for ing in onto.get("ingredientes_modificables", []):
                    i_norm = normalize_text(ing)
                    if i_norm not in self.ingredients:
                        self.ingredients.append(i_norm)
            except Exception:
                pass

        # Ordenar sinónimos de mayor a menor longitud para evitar coincidencias parciales
        self.sorted_synonyms = sorted(
            self.synonym_to_canonical.keys(),
            key=lambda s: len(s),
            reverse=True,
        )
        self.sorted_ingredients = sorted(self.ingredients, key=len, reverse=True)
        self.sorted_exclusions = sorted(
            [normalize_text(x) for x in self.exclusion_markers],
            key=len,
            reverse=True,
        )

    def extract(self, text: str) -> Dict[str, Any]:
        """Extrae ítems (cantidad, unidad, producto, exclusiones y modificaciones)."""
        norm = normalize_text(text)
        if not norm:
            return {"items": [], "restricciones_globales": [], "comanda_texto": "Texto vacío."}

        # Detectar restricción global (ej. "todo sin picante", "soy alérgico al huevo")
        restricciones_globales: List[str] = []
        global_match = re.search(r"\btodo\s+(sin\s+[a-z0-9\s]+?)(?:,|;|\bdale\b|$)", norm)
        if global_match:
            restricciones_globales.append(global_match.group(1).strip())
        allergy_match = re.search(r"\balergic[oa]\s+al?\s+([a-z]+)", norm)
        if allergy_match:
            restricciones_globales.append(f"sin {allergy_match.group(1).strip()}")

        # Buscar apariciones de productos en orden de aparición sin solapamiento
        spans: List[Tuple[int, int, str, str]] = []
        occupied = [False] * len(norm)
        for syn in self.sorted_synonyms:
            pattern = r"\b" + re.escape(syn) + r"\b"
            for m in re.finditer(pattern, norm):
                s, e = m.start(), m.end()
                if any(occupied[s:e]):
                    continue
                for pos in range(s, e):
                    occupied[pos] = True
                spans.append((s, e, syn, self.synonym_to_canonical[syn]))

        spans.sort(key=lambda item: item[0])

        items: List[Dict[str, Any]] = []
        for idx, (s, e, syn, canonical) in enumerate(spans):
            prev_end = spans[idx - 1][1] if idx > 0 else 0
            next_start = spans[idx + 1][0] if idx + 1 < len(spans) else len(norm)

            left_ctx = norm[prev_end:s].strip()
            right_ctx = norm[e:next_start].strip()

            qty = 1
            unit: Optional[str] = None

            # Buscar unidad inmediatamente antes (ej. "una porcion de", "doble porcion de")
            unit_pattern = r"(?:\b(" + "|".join(re.escape(u) for u in sorted(self.units, key=len, reverse=True)) + r")\s+de\s*)$"
            um = re.search(unit_pattern, left_ctx)
            if um:
                raw_unit = um.group(1)
                unit = self.UNIT_CANONICAL_MAP.get(raw_unit, raw_unit)
                left_for_qty = left_ctx[:um.start()].strip()
            else:
                left_for_qty = left_ctx

            # Buscar multiplicadores compuestos ("media docena", "un par de") o cantidad al final del contexto izquierdo
            left_clean = re.sub(r"\s+de$", "", left_for_qty).strip()
            if re.search(r"\bmedia\s+docena$", left_clean):
                qty = 6
            elif re.search(r"\b(?:un\s+)?par$", left_clean):
                qty = 2
            else:
                qty_tokens = re.findall(r"\b[a-z0-9]+\b", left_clean)
                if qty_tokens:
                    last_tok = qty_tokens[-1]
                    if last_tok.isdigit():
                        qty = int(last_tok)
                    elif last_tok in self.number_words:
                        qty = self.number_words[last_tok]

            # Evitar confundir el producto dentro de una queja o pregunta sin cantidad/verbo de pedido
            exclusiones: List[str] = []
            adiciones: List[str] = []
            modificaciones: List[str] = []

            # Analizar contexto derecho en busca de exclusiones ("sin cebolla", "cero tomate", etc.)
            right_ctx_local = re.sub(r"\btodo\s+sin\s+[a-z0-9\s]+", "", right_ctx).strip()
            for exc_marker in self.sorted_exclusions:
                exc_pat = (
                    r"\b"
                    + re.escape(exc_marker)
                    + r"\s+([a-z]+(?:\s+(?:y|ni)\s+[a-z]+)?)"
                )
                for em in re.finditer(exc_pat, right_ctx_local):
                    raw_target = em.group(1).strip()
                    parts = re.split(r"\s+(?:y|ni)\s+", raw_target)
                    for part in parts:
                        part = part.strip()
                        if part == "sebolla":
                            part = "cebolla"
                        if part in self.sorted_ingredients or part in ("picante", "sal", "hielo"):
                            if part not in exclusiones:
                                exclusiones.append(part)

            # Analizar adiciones ("con extra queso", "tocino", etc.)
            add_pat = r"\b(?:con\s+extra|con|extra|agregale)\s+([a-z]+(?:\s+[a-z]+)?)"
            for am in re.finditer(add_pat, right_ctx):
                cand = am.group(1).strip()
                matched_ing = next(
                    (ing for ing in self.sorted_ingredients if cand.startswith(ing)),
                    None,
                )
                if matched_ing and matched_ing not in exclusiones:
                    label = f"extra {matched_ing}" if "extra" in am.group(0) else matched_ing
                    if label not in adiciones:
                        adiciones.append(label)

            # Detectar ingredientes listados tras coma después de "con ..." (ej. "con extra queso, tocino")
            if adiciones:
                for ing in self.sorted_ingredients:
                    if re.search(r",\s*" + re.escape(ing) + r"\b", right_ctx):
                        if ing not in exclusiones and ing not in adiciones:
                            adiciones.append(ing)

            # Modificaciones de preparación ("bien cocida", "heladitas", etc.)
            for mod_phrase in self.DEFAULT_MODIFICATION_PHRASES:
                if mod_phrase in right_ctx and mod_phrase not in exclusiones:
                    if not (mod_phrase.startswith("sin ") and mod_phrase[4:] in exclusiones):
                        modificaciones.append(mod_phrase)

            items.append({
                "cantidad": qty,
                "unidad": unit,
                "producto_detectado": syn,
                "producto_normalizado": canonical,
                "exclusiones": exclusiones,
                "adiciones": adiciones,
                "modificaciones": modificaciones,
            })

        # Construir comanda resumida legible
        if items:
            comanda_parts: List[str] = []
            for it in items:
                seg = f"{it['cantidad']}x"
                if it["unidad"]:
                    seg += f" ({it['unidad']})"
                seg += f" {it['producto_normalizado']}"
                if it["adiciones"]:
                    seg += " con " + ", ".join(it["adiciones"])
                if it["exclusiones"]:
                    seg += " sin " + " y ".join(it["exclusiones"])
                if it["modificaciones"]:
                    seg += " [" + ", ".join(it["modificaciones"]) + "]"
                comanda_parts.append(seg)
            comanda_texto = ", ".join(comanda_parts)
            if restricciones_globales:
                comanda_texto += "; global: " + ", ".join(restricciones_globales)
        else:
            comanda_texto = (
                "No se detectaron productos de pedido directo en el texto "
                "(posible consulta, saludo o reclamo)."
            )

        return {
            "items": items,
            "restricciones_globales": restricciones_globales,
            "comanda_texto": comanda_texto,
        }

