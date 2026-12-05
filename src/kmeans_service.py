"""Web-facing adapter for the project k-Means model."""

import threading
from typing import Any, Dict, Optional

from src import kmeans_model


class KMeansService:
    """Runs k-Means without writing generated files during web requests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.module: Any = None
        self.bundle: Any = None
        self.extractor: Any = None
        self.artifacts: Any = None
        self.error: Optional[str] = None
        self.training = False
        self.training_status = "Esperando inicialización"

    def _ensure_initialized(self) -> None:
        with self._lock:
            if self.bundle is not None or self.error is not None:
                return
            try:
                self.module = kmeans_model
                self.bundle = self.module.load_and_clean_dataset()
                self.extractor = self.module.DirectOrderExtractor()
                self.training_status = "Dataset cargado; iniciando k-Means"
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                self.training_status = "Error al cargar k-Means"

    def start_training(self) -> Dict[str, Any]:
        self._ensure_initialized()
        with self._lock:
            if self.error:
                return {"ok": False, "error": self.error}
            if self.training:
                return {"ok": False, "error": "El entrenamiento k-Means ya está en curso."}
            self.training = True
            self.error = None
            self.training_status = "Entrenando k-Means y evaluando k=3..6..."
            worker = threading.Thread(target=self._train_worker, daemon=True)
            worker.start()
        return {"ok": True}

    def _train_worker(self) -> None:
        try:
            artifacts = self.module.train_unsupervised_pipeline(self.bundle.texts_only)
            with self._lock:
                self.artifacts = artifacts
                self.training_status = "Entrenamiento completado"
        except Exception as exc:
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.training_status = "Error en entrenamiento"
        finally:
            with self._lock:
                self.training = False

    def get_status(self) -> Dict[str, Any]:
        self._ensure_initialized()
        with self._lock:
            if self.bundle is None:
                return {
                    "ok": False,
                    "training": self.training,
                    "status": self.training_status,
                    "error": self.error,
                }

            bundle = self.bundle
            payload: Dict[str, Any] = {
                "ok": True,
                "training": self.training,
                "status": self.training_status,
                "error": self.error,
                "dataset": {
                    "source": bundle.source_name,
                    "loaded": bundle.total_loaded,
                    "empty_removed": bundle.null_or_empty_removed,
                    "duplicates_removed": bundle.duplicates_removed,
                    "valid": bundle.valid_count,
                },
                "trained": self.artifacts is not None,
            }
            if self.artifacts is None:
                return payload

            artifacts = self.artifacts
            rows = []
            for idx, row in bundle.df_clean.iterrows():
                comanda = row.get("comanda_final")
                if comanda is None or not self.module.pd.notna(comanda) or not str(comanda).strip():
                    comanda = row.get("comanda")
                rows.append({
                    "idx": int(idx),
                    "id": str(row["id"]),
                    "cluster": int(artifacts.labels[idx]),
                    "label": artifacts.cluster_labels[int(artifacts.labels[idx])],
                    "similarity": float(artifacts.sim_to_centroid[idx]),
                    "text": str(row["texto"]),
                    "comanda": str(comanda).strip() if comanda is not None and self.module.pd.notna(comanda) else "",
                    "coords": [float(x) for x in artifacts.coords_3d[idx]],
                })
            payload["model"] = {
                "trained_at": artifacts.trained_at,
                "best_k": int(artifacts.best_k),
                "silhouette": float(artifacts.best_silhouette),
                "inertia": float(artifacts.best_inertia),
                "eval_metrics": artifacts.eval_metrics,
                "distribution": artifacts.cluster_distribution,
                "comparison_sample_size": int(artifacts.comparison_sample_size),
                "comparison": artifacts.comparison_results,
                "explained_variance": [
                    float(x) for x in artifacts.svd_model.explained_variance_ratio_
                ],
                "records": rows,
            }
            return payload

    def analyze(self, text: str) -> Dict[str, Any]:
        self._ensure_initialized()
        with self._lock:
            if self.error:
                return {"ok": False, "error": self.error}
            if self.artifacts is None:
                return {"ok": False, "error": "El modelo k-Means todavía no está entrenado."}
            bundle = self.bundle
            artifacts = self.artifacts
            extractor = self.extractor

        normalized = " ".join(text.split())
        analysis = self.module.analyze_message_unsupervised(text, artifacts)
        extracted = extractor.extract(text)
        matches = bundle.df_clean[
            bundle.df_clean["texto"].str.replace(r"\s+", " ", regex=True).str.strip() == normalized
        ]
        matched = matches.iloc[0] if not matches.empty else None
        stored_final = ""
        stored_order = ""
        if matched is not None:
            final_value = matched.get("comanda_final")
            order_value = matched.get("comanda")
            if final_value is not None and self.module.pd.notna(final_value):
                stored_final = str(final_value).strip()
            if order_value is not None and self.module.pd.notna(order_value):
                stored_order = str(order_value).strip()

        if matched is not None and (stored_final or stored_order):
            source = f"Registro del dataset (ID: {matched['id']}) con comanda registrada"
        elif matched is not None:
            source = f"Registro del dataset (ID: {matched['id']}) sin comanda registrada"
        else:
            source = "Mensaje nuevo"

        items = []
        for item in extracted["items"]:
            mods = []
            if item["exclusiones"]:
                mods.append("sin " + ", ".join(item["exclusiones"]))
            if item["adiciones"]:
                mods.append("con " + ", ".join(item["adiciones"]))
            if item["modificaciones"]:
                mods.extend(item["modificaciones"])
            items.append({
                "quantity": item["cantidad"],
                "unit": item["unidad"] or "-",
                "product": item["producto_normalizado"],
                "modifications": " | ".join(mods) or "-",
            })

        return {
            "ok": True,
            "cluster": int(analysis["cluster"]),
            "label": analysis["etiqueta"],
            "similarity": float(analysis["similitud_centroide"]),
            "top_terms": analysis["top_terminos_cluster"],
            "message_terms": analysis["terminos_mensaje"],
            "examples": analysis["ejemplos_similares"],
            "source": source,
            "stored_final": stored_final,
            "stored_order": stored_order,
            "direct_order": extracted["comanda_texto"],
            "global_restrictions": extracted["restricciones_globales"],
            "items": items,
        }
