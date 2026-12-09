"""Inference, evaluation artifacts, and background training for the Leiden pipeline."""

import csv
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from src.kmeans_model import DirectOrderExtractor
from src.preprocessing.text_cleaner import tokenize_and_clean
from src.vectorization.ppmi_svd import PPMISVDVectorizer
from src.vectorization.structural_features import StructuralFeatureExtractor


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", "dataset")
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

INFERENCE_BUNDLE_PATH = os.path.join(MODELS_DIR, "inference_bundle.joblib")
VOCAB_PATH = os.path.join(MODELS_DIR, "vocab_nostop.json")
PPMI_PATH = os.path.join(MODELS_DIR, "ppmi_svd_nostop.npz")
ONTOLOGY_PATH = os.path.join(RAW_DIR, "menu_ontology.json")
PHASE45_PATH = os.path.join(REPORTS_DIR, "phase4_5_summary.json")
PHASE6_PATH = os.path.join(REPORTS_DIR, "phase6_evaluation.json")
ABLATION_PATH = os.path.join(REPORTS_DIR, "ablation_table.csv")
EDA_PATH = os.path.join(REPORTS_DIR, "eda_summary.json")
CLUSTERING_PATH = os.path.join(PROCESSED_DIR, "clustering_outputs.npz")
REDUCED_PATH = os.path.join(PROCESSED_DIR, "reduced_spaces.npz")
VECTORIZATION_PATH = os.path.join(PROCESSED_DIR, "vectors_pedidos.npz")


class LeidenService:
    """Serves the existing unsupervised model and runs its scripts off-request."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._train_state: Dict[str, Any] = self._default_train_state()
        self._load_error: Optional[str] = None
        self._loaded = False
        self._load_artifacts()

    @staticmethod
    def _default_train_state() -> Dict[str, Any]:
        return {
            "running": False,
            "stage": "idle",
            "stage_label": "Listo para entrenar Leiden",
            "active_node": "idle",
            "progress_pct": 0.0,
            "logs": [],
            "error": None,
            "started_at": None,
            "finished_at": None,
            "live_metrics": {
                "leiden_sweep": [],
                "gmm_sweep": [],
                "phase_reports": {},
            },
        }

    def _log(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        with self._lock:
            logs = self._train_state["logs"]
            logs.append(f"[{timestamp}] {message}")
            self._train_state["logs"] = logs[-150:]

    def _load_artifacts(self) -> None:
        required = [
            INFERENCE_BUNDLE_PATH,
            VOCAB_PATH,
            PPMI_PATH,
            ONTOLOGY_PATH,
        ]
        missing = [path for path in required if not os.path.isfile(path)]
        if missing:
            self._load_error = "Faltan artefactos requeridos: " + ", ".join(
                os.path.relpath(path, PROJECT_ROOT) for path in missing
            )
            self._loaded = False
            return

        try:
            bundle = joblib.load(INFERENCE_BUNDLE_PATH)
            ppmi_vectorizer = PPMISVDVectorizer.load(VOCAB_PATH, PPMI_PATH)
            structural_extractor = StructuralFeatureExtractor(ONTOLOGY_PATH)
            structural_extractor.scaler = bundle["scaler"]

            corpus_texts = [str(text) for text in bundle["corpus_texts"]]
            corpus_vectors = np.asarray(bundle["corpus_vectors"], dtype=np.float32)
            if len(corpus_texts) != len(corpus_vectors):
                raise ValueError(
                    "Las longitudes de corpus_texts y corpus_vectors del bundle no coinciden."
                )

            leiden_labels = None
            if os.path.isfile(CLUSTERING_PATH):
                with np.load(CLUSTERING_PATH) as outputs:
                    if "leiden_labels" in outputs.files:
                        candidate_labels = outputs["leiden_labels"].astype(np.int32)
                        if len(candidate_labels) == len(corpus_vectors):
                            leiden_labels = candidate_labels

            phase6 = self._read_json(PHASE6_PATH, required=False) or {}
            cluster_profiles = phase6.get("cluster_profiles_main", {})
            self._bundle = bundle
            self._ppmi_vectorizer = ppmi_vectorizer
            self._structural_extractor = structural_extractor
            self._corpus_texts = corpus_texts
            self._corpus_vectors = corpus_vectors
            self._leiden_labels = leiden_labels
            self._cluster_profiles = cluster_profiles
            self._gmm_keywords = bundle.get("cluster_keywords", {})
            self._order_extractor = DirectOrderExtractor(Path(ONTOLOGY_PATH))
            self._loaded = True
            self._load_error = None
        except Exception as exc:
            self._loaded = False
            self._load_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _read_json(path: str, required: bool = True) -> Optional[Dict[str, Any]]:
        if not os.path.isfile(path):
            if required:
                raise FileNotFoundError(os.path.relpath(path, PROJECT_ROOT))
            return None
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_loaded": self._loaded,
            "load_error": self._load_error,
            "leiden_labels_available": (
                self._loaded and self._leiden_labels is not None
            ),
            "metrics_available": all(os.path.isfile(path) for path in (PHASE45_PATH, PHASE6_PATH, ABLATION_PATH)),
        }

    def get_training_status(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._train_state)

    def get_examples(self, limit: int = 50) -> Dict[str, Any]:
        examples: List[Dict[str, str]] = []
        missing: List[str] = []
        for split in ("train", "val", "test"):
            path = os.path.join(DATASET_DIR, f"{split}.json")
            if not os.path.isfile(path):
                missing.append(os.path.relpath(path, PROJECT_ROOT))
                continue
            with open(path, "r", encoding="utf-8") as file:
                rows = json.load(file)
            for index, row in enumerate(rows):
                text = str(row.get("texto", "")).strip()
                if text:
                    examples.append({
                        "id": f"{split}:{index}",
                        "split": split,
                        "texto": text,
                    })
                if len(examples) >= max(1, min(int(limit), 200)):
                    return {"ok": True, "examples": examples, "missing_files": missing}
        return {"ok": True, "examples": examples, "missing_files": missing}

    def _resolve_example(self, example_id: str) -> Tuple[str, str]:
        try:
            split, raw_index = example_id.split(":", 1)
            index = int(raw_index)
        except (ValueError, AttributeError):
            raise ValueError("example_id debe tener el formato train:0, val:0 o test:0.")
        if split not in ("train", "val", "test") or index < 0:
            raise ValueError("El identificador del ejemplo del dataset no es válido.")
        path = os.path.join(DATASET_DIR, f"{split}.json")
        with open(path, "r", encoding="utf-8") as file:
            rows = json.load(file)
        if index >= len(rows):
            raise ValueError(f"No existe el ejemplo {example_id}.")
        text = str(rows[index].get("texto", "")).strip()
        if not text:
            raise ValueError(f"El ejemplo {example_id} no contiene texto.")
        return text, f"dataset:{example_id}"

    def analyze(self, text: Optional[str] = None, example_id: Optional[str] = None) -> Dict[str, Any]:
        if not self._loaded:
            return {"ok": False, "error": self._load_error or "Los artefactos Leiden no están cargados."}
        source = "texto_libre"
        if example_id:
            try:
                text, source = self._resolve_example(example_id)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                return {"ok": False, "error": str(exc)}
        text = (text or "").strip()
        if not text:
            return {"ok": False, "error": "Ingresa un texto o selecciona un ejemplo del dataset."}

        tokens_base = tokenize_and_clean(text, remove_stopwords=False)
        tokens_nostop = tokenize_and_clean(text, remove_stopwords=True)
        ppmi = self._ppmi_vectorizer.transform([tokens_nostop])
        raw_struct, scaled_struct = self._structural_extractor.transform(
            [text], [tokens_base], [tokens_nostop]
        )
        combined = normalize(np.hstack([ppmi, scaled_struct]), norm="l2").astype(np.float32)
        similarities = cosine_similarity(combined, self._corpus_vectors)[0]
        order = np.argsort(-similarities)

        # Proyección segura en el espacio UMAP usando interpolación k-NN sobre embedding_
        # (evita crashes de bytecode Numba al cargar umap_model serializado desde otra versión de Python)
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

        nearest_index = int(order[0])
        leiden_cluster = (
            int(self._leiden_labels[nearest_index])
            if self._leiden_labels is not None
            else None
        )
        if leiden_cluster is not None:
            similar_indices = [
                int(i) for i in order
                if self._leiden_labels[int(i)] == leiden_cluster
            ][:3]
            profile = self._cluster_profiles.get(str(leiden_cluster), {})
            terms = profile.get("top_keywords_log_odds", [])
            terms_source = "leiden"
        else:
            similar_indices = [int(i) for i in order[:3]]
            terms = self._gmm_keywords.get(int(gmm_order[0]), [])
            terms_source = "gmm"
        feature_values = dict(zip(self._structural_extractor.feature_names, raw_struct[0].tolist()))
        feature_names = self._structural_extractor.feature_names
        structure = {
            name: round(float(feature_values[name]), 4)
            for name in feature_names
        }

        extracted = self._order_extractor.extract(text)
        items_estructurados: List[Dict[str, Any]] = []
        for item in extracted["items"]:
            mods: List[str] = []
            if item["exclusiones"]:
                mods.append("sin " + ", ".join(item["exclusiones"]))
            if item["adiciones"]:
                mods.append("con " + ", ".join(item["adiciones"]))
            if item["modificaciones"]:
                mods.extend(item["modificaciones"])
            items_estructurados.append({
                "cantidad": item["cantidad"],
                "unidad": item["unidad"] or "-",
                "producto": item["producto_normalizado"],
                "producto_detectado": item["producto_detectado"],
                "exclusiones": item["exclusiones"],
                "adiciones": item["adiciones"],
                "modificaciones": " | ".join(mods) or "-",
            })

        contrato_json = {
            "modelo": "Leiden (k-NN + UMAP + GMM + LOF)",
            "cluster_leiden": leiden_cluster,
            "gmm_cluster": int(gmm_order[0]),
            "lof_estado": "atipico" if lof_prediction == -1 else "normal",
            "comanda": extracted["comanda_texto"],
            "restricciones_globales": extracted["restricciones_globales"],
            "items": [
                {
                    "cantidad": it["cantidad"],
                    "unidad": None if it["unidad"] == "-" else it["unidad"],
                    "producto": it["producto"],
                    "exclusiones": it["exclusiones"],
                    "adiciones": it["adiciones"],
                }
                for it in items_estructurados
            ],
        }

        return {
            "ok": True,
            "texto": text,
            "source": source,
            "comanda_estructurada": extracted["comanda_texto"],
            "restricciones_globales": extracted["restricciones_globales"],
            "items": items_estructurados,
            "contrato_json": contrato_json,
            "tokens_preprocesados": tokens_nostop,
            "tokens_base": tokens_base,
            "cluster_leiden": {
                "id": leiden_cluster,
                "similitud_coseno": round(float(similarities[nearest_index]), 4),
                "metodo_asignacion": "vecino_coseno_mas_cercano",
                "disponible": leiden_cluster is not None,
                "nota": (
                    "Leiden es transductivo; se asigna la etiqueta del vecino de entrenamiento más cercano."
                    if leiden_cluster is not None
                    else "Se calculó la similitud con el corpus, pero las etiquetas Leiden aún no existen. Ejecuta el entrenamiento para generarlas."
                ),
            },
            "gmm": {
                "cluster_id": int(gmm_order[0]),
                "probabilidades": [
                    {"cluster_id": int(index), "probabilidad": float(probabilities[index])}
                    for index in range(len(probabilities))
                ],
            },
            "lof": {
                "estado": "atipico" if lof_prediction == -1 else "normal",
                "is_outlier": lof_prediction == -1,
                "puntaje": round(lof_score, 4),
            },
            "features_estructurales": structure,
            "terminos_source": terms_source,
            "top_terminos_log_odds": [
                {"termino": str(item[0]), "puntaje": float(item[1])}
                for item in terms
            ],
            "ejemplos_similares_mismo_cluster": [
                {
                    "texto": self._corpus_texts[index],
                    "similitud_coseno": round(float(similarities[index]), 4),
                    "mismo_cluster": leiden_cluster is not None,
                }
                for index in similar_indices
            ],
        }

    def get_metrics(self) -> Dict[str, Any]:
        missing: List[str] = []
        phase45 = self._read_json(PHASE45_PATH, required=False)
        phase6 = self._read_json(PHASE6_PATH, required=False)
        eda = self._read_json(EDA_PATH, required=False)
        if phase45 is None:
            missing.append(os.path.relpath(PHASE45_PATH, PROJECT_ROOT))
        if phase6 is None:
            missing.append(os.path.relpath(PHASE6_PATH, PROJECT_ROOT))

        ablation: List[Dict[str, Any]] = []
        if os.path.isfile(ABLATION_PATH):
            with open(ABLATION_PATH, "r", encoding="utf-8-sig", newline="") as file:
                ablation = list(csv.DictReader(file))
        else:
            missing.append(os.path.relpath(ABLATION_PATH, PROJECT_ROOT))

        plot_data: Dict[str, Any] = {
            "umap_2d": None,
            "lof_distribution": None,
            "umap_missing_files": [],
            "umap_notice": None,
        }
        if not os.path.isfile(REDUCED_PATH):
            plot_data["umap_missing_files"].append(os.path.relpath(REDUCED_PATH, PROJECT_ROOT))
        if not os.path.isfile(CLUSTERING_PATH):
            plot_data["umap_missing_files"].append(os.path.relpath(CLUSTERING_PATH, PROJECT_ROOT))
        if os.path.isfile(REDUCED_PATH) and os.path.isfile(CLUSTERING_PATH):
            with np.load(REDUCED_PATH) as reduced, np.load(CLUSTERING_PATH) as clusters:
                needed = ("umap2d_ppmi_struct",)
                absent_keys = [key for key in needed if key not in reduced.files]
                if "leiden_labels" not in clusters.files:
                    absent_keys.append("clustering_outputs.npz:leiden_labels")
                if absent_keys:
                    plot_data["umap_missing_files"].extend(absent_keys)
                else:
                    coords = reduced["umap2d_ppmi_struct"]
                    labels = clusters["leiden_labels"]
                    outliers = clusters["lof_is_outlier"] if "lof_is_outlier" in clusters.files else None
                    if len(coords) != len(labels):
                        plot_data["umap_notice"] = (
                            "Las coordenadas y etiquetas no están alineadas; ejecuta el entrenamiento para regenerar la gráfica."
                        )
                    else:
                        plot_data["umap_2d"] = [
                            {
                                "x": float(point[0]),
                                "y": float(point[1]),
                                "cluster": int(labels[index]),
                                "outlier": bool(outliers[index]) if outliers is not None and index < len(outliers) else None,
                            }
                            for index, point in enumerate(coords)
                        ]
                        if outliers is not None:
                            plot_data["lof_distribution"] = {
                                "normal": int((~outliers.astype(bool)).sum()),
                                "atipico": int(outliers.astype(bool).sum()),
                                "source": "data/processed/clustering_outputs.npz",
                            }
        if plot_data["umap_missing_files"]:
            plot_data["umap_notice"] = (
                "La proyección UMAP 2D no está disponible todavía. Ejecuta el entrenamiento para generar los archivos faltantes."
            )

        if plot_data["lof_distribution"] is None and phase45 and eda:
            total = eda.get("con_stopwords", {}).get("n_docs")
            flagged = phase45.get("lof", {}).get("n_outliers")
            if isinstance(total, int) and isinstance(flagged, int) and flagged <= total:
                plot_data["lof_distribution"] = {
                    "normal": total - flagged,
                    "atipico": flagged,
                    "source": "reports/phase4_5_summary.json + reports/eda_summary.json",
                }

        selected_configs = (
            "PPMI+SVD (nostop)",
            "FastText (nostop)",
            "Estructurales + UMAP",
            "PPMI+Estruct (nostop)",
            "PPMI+Estruct + UMAP + GMM",
            "Autoencoder Denoising + GMM",
        )
        comparison = [
            row for row in ablation
            if any(config in row.get("config", "") for config in selected_configs)
        ]
        feature_names_path = os.path.join(MODELS_DIR, "structural_feature_names.json")
        feature_names = None
        if os.path.isfile(feature_names_path):
            with open(feature_names_path, "r", encoding="utf-8") as file:
                feature_names = json.load(file)
        else:
            missing.append(os.path.relpath(feature_names_path, PROJECT_ROOT))

        if plot_data["umap_notice"] is None and plot_data["umap_2d"] is None:
            plot_data["umap_notice"] = (
                "No hay coordenadas UMAP 2D disponibles. Ejecuta el entrenamiento para generar la gráfica."
            )

        return {
            "ok": True,
            "metrics": {
                "corpus_documents": (
                    eda.get("sin_stopwords", {}).get("n_docs")
                    if eda else None
                ),
                "best_leiden": phase45.get("best_leiden") if phase45 else None,
                "best_gmm": phase45.get("best_gmm") if phase45 else None,
                "lof": phase45.get("lof") if phase45 else None,
                "contrast_ae_gmm": phase45.get("contrast_ae_gmm") if phase45 else None,
                "umap_seed_stability": phase45.get("umap_seed_stability") if phase45 else None,
                "denoising_ae_mse": phase45.get("denoising_ae_mse") if phase45 else None,
                "ablation": phase6.get("ablation") if phase6 else None,
                "lof_audit": phase6.get("lof_audit") if phase6 else None,
            },
            "charts": {
                **plot_data,
                "leiden_sweep": phase45.get("leiden_sweep") if phase45 else None,
                "gmm_sweep": phase45.get("gmm_sweep") if phase45 else None,
                "ablation": ablation,
                "comparison": comparison,
                "structural_feature_names": feature_names,
            },
            "missing_files": sorted(set(missing)),
        }

    def start_training(self) -> Dict[str, Any]:
        with self._lock:
            if self._train_state["running"]:
                return {"ok": False, "error": "Ya hay un reentrenamiento Leiden en curso."}
            self._train_state = self._default_train_state()
            self._train_state.update({
                "running": True,
                "stage": "data_prep",
                "stage_label": "Preparando rutas de entrada...",
                "active_node": "data_prep",
                "progress_pct": 1.0,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
        threading.Thread(target=self._run_training_worker, daemon=True).start()
        return {"ok": True, "status": self.get_training_status()}

    def _stage(self, stage: str, label: str, progress: float) -> None:
        active_nodes = {
            "data_prep": "preprocess",
            "eda": "preprocess",
            "vectorization": "vectorization",
            "clustering": "reduction",
            "train_inference": "graph",
            "evaluation": "validation",
        }
        with self._lock:
            self._train_state.update({
                "stage": stage,
                "stage_label": label,
                "active_node": active_nodes.get(stage, stage),
                "progress_pct": round(progress, 1),
            })
        self._log(label)

    def _record_training_output(self, stage: str, line: str) -> None:
        if stage == "clustering":
            leiden_match = re.search(
                r"res=\s*([-+0-9.eE]+)\s*\|\s*clusters=\s*(\d+)\s*\|\s*"
                r"mod=\s*([-+0-9.eE]+)\s*\|\s*DB=\s*([-+0-9.eE]+|None)\s*\|\s*"
                r"CH=\s*([-+0-9.eE]+|None)",
                line,
            )
            gmm_match = re.search(
                r"k=\s*(\d+)\s*\|\s*BIC=\s*([-+0-9.eE]+)\s*\|\s*"
                r"DB=\s*([-+0-9.eE]+|None)\s*\|\s*CH=\s*([-+0-9.eE]+|None)",
                line,
            )
            with self._lock:
                live = self._train_state["live_metrics"]
                if leiden_match:
                    values = leiden_match.groups()
                    live["leiden_sweep"].append({
                        "resolution": float(values[0]),
                        "n_clusters": int(values[1]),
                        "modularity": float(values[2]),
                        "davies_bouldin": (
                            float(values[3]) if values[3] != "None" else None
                        ),
                        "calinski_harabasz": (
                            float(values[4]) if values[4] != "None" else None
                        ),
                    })
                    self._train_state["active_node"] = "graph"
                if gmm_match:
                    values = gmm_match.groups()
                    live["gmm_sweep"].append({
                        "k": int(values[0]),
                        "bic": float(values[1]),
                        "davies_bouldin": (
                            float(values[2]) if values[2] != "None" else None
                        ),
                        "calinski_harabasz": (
                            float(values[3]) if values[3] != "None" else None
                        ),
                    })
                    self._train_state["active_node"] = "graph"
                if "LOF Atípicos:" in line:
                    self._train_state["active_node"] = "graph"
                if "Resumen Fase 4-5 guardado" in line:
                    self._train_state["active_node"] = "validation"
            if "Reduciendo " in line or "Autoencoder Denoising entrenado" in line:
                with self._lock:
                    self._train_state["active_node"] = "reduction"
            elif "Barrido Leiden" in line or "Barrido GMM" in line:
                with self._lock:
                    self._train_state["active_node"] = "graph"
        self._log(line)

    def _capture_phase_artifacts(self, stage: str) -> None:
        reports: Dict[str, Any] = {}
        if stage == "eda":
            reports["eda_summary"] = self._read_json(EDA_PATH)
        elif stage == "vectorization":
            if not os.path.isfile(VECTORIZATION_PATH):
                raise FileNotFoundError(os.path.relpath(VECTORIZATION_PATH, PROJECT_ROOT))
            with np.load(VECTORIZATION_PATH) as vectors:
                reports["vectorization"] = {
                    "representations": {
                        key: list(vectors[key].shape) for key in vectors.files
                    },
                }
            feature_names_path = os.path.join(MODELS_DIR, "structural_feature_names.json")
            if os.path.isfile(feature_names_path):
                with open(feature_names_path, "r", encoding="utf-8") as file:
                    reports["vectorization"]["structural_feature_names"] = json.load(file)
        elif stage == "clustering":
            phase45 = self._read_json(PHASE45_PATH)
            if phase45 is not None:
                reports["phase4_5_summary"] = phase45
                with self._lock:
                    live = self._train_state["live_metrics"]
                    live["leiden_sweep"] = phase45.get("leiden_sweep", [])
                    live["gmm_sweep"] = phase45.get("gmm_sweep", [])
        elif stage == "train_inference":
            self._load_artifacts()
            if not self._loaded:
                raise RuntimeError(
                    "No se pudo cargar el bundle de inferencia recién generado: "
                    + (self._load_error or "error desconocido")
                )
            reports["inference_bundle"] = {
                "model_loaded": True,
                "corpus_documents": len(self._corpus_texts),
                "leiden_labels_available": self._leiden_labels is not None,
            }
        elif stage == "evaluation":
            phase6 = self._read_json(PHASE6_PATH)
            if phase6 is not None:
                reports["phase6_evaluation"] = phase6
            if not os.path.isfile(ABLATION_PATH):
                raise FileNotFoundError(os.path.relpath(ABLATION_PATH, PROJECT_ROOT))
            with open(ABLATION_PATH, "r", encoding="utf-8-sig", newline="") as file:
                reports["ablation_table"] = list(csv.DictReader(file))
        if reports:
            with self._lock:
                self._train_state["live_metrics"]["phase_reports"].update(reports)

    def _stage_missing_raw_inputs(self) -> None:
        os.makedirs(RAW_DIR, exist_ok=True)
        input_names = (
            "train.json",
            "val.json",
            "test.json",
            "dataset_pedidos_lote1.csv",
        )
        for name in input_names:
            raw_path = os.path.join(RAW_DIR, name)
            dataset_path = os.path.join(DATASET_DIR, name)
            if os.path.isfile(raw_path):
                continue
            if not os.path.isfile(dataset_path):
                raise FileNotFoundError(
                    f"No se puede preparar data/raw/{name}: tampoco existe data/dataset/{name}."
                )
            shutil.copy2(dataset_path, raw_path)
            self._log(f"Copiado data/dataset/{name} -> data/raw/{name} para data_prep.py")

    def _run_training_worker(self) -> None:
        phases = [
            ("data_prep", 4, "src/data_prep.py", "Preparando el corpus"),
            ("eda", 16, "src/eda.py", "Ejecutando EDA"),
            ("vectorization", 28, "src/vectorization/run_vectorization.py", "Entrenando PPMI+SVD, FastText y features"),
            ("clustering", 52, "src/clustering/run_clustering.py", "Calculando UMAP, Leiden, GMM, LOF y Autoencoder"),
            ("train_inference", 75, "src/clustering/train_inference.py", "Generando bundle para inferencia"),
            ("evaluation", 87, "src/evaluation/run_evaluation.py", "Calculando métricas y ablaciones"),
        ]
        try:
            self._stage_missing_raw_inputs()
            for stage, progress, relative_script, label in phases:
                script = os.path.join(PROJECT_ROOT, *relative_script.split("/"))
                if not os.path.isfile(script):
                    raise FileNotFoundError(f"No existe el script requerido: {relative_script}")
                self._stage(stage, label, progress)
                process_env = os.environ.copy()
                process_env["PYTHONIOENCODING"] = "utf-8"
                process = subprocess.Popen(
                    [sys.executable, "-u", script],
                    cwd=PROJECT_ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=process_env,
                )
                if process.stdout is None:
                    raise RuntimeError(f"No se pudo leer stdout de {relative_script}.")
                for line in process.stdout:
                    clean_line = line.rstrip()
                    if clean_line:
                        self._record_training_output(stage, clean_line)
                return_code = process.wait()
                if return_code:
                    raise RuntimeError(
                        f"{relative_script} terminó con código {return_code}; consulte los logs."
                    )
                self._capture_phase_artifacts(stage)

            self._stage("recarga", "Recargando artefactos recién entrenados", 97)
            self._load_artifacts()
            if not self._loaded:
                raise RuntimeError(
                    "El pipeline terminó, pero no se pudo cargar el bundle de inferencia: "
                    + (self._load_error or "error desconocido")
                )
            with self._lock:
                self._train_state.update({
                    "running": False,
                    "stage": "done",
                    "stage_label": "Pipeline Leiden completado",
                    "active_node": "done",
                    "progress_pct": 100.0,
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
            self._log("Reentrenamiento finalizado correctamente.")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._log(f"ERROR: {error}")
            with self._lock:
                self._train_state.update({
                    "running": False,
                    "stage": "error",
                    "stage_label": "Error durante el reentrenamiento Leiden",
                    "active_node": "error",
                    "error": error,
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
