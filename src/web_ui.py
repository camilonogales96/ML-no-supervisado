"""Servidor web ligero en Python puro (sin dependencias externas) para el
Sistema de Síntesis de Pedidos con Aprendizaje No Supervisado (DBSCAN).

Endpoints:
- GET  /                  -> Interfaz web (src/ui/index.html)
- GET  /api/status        -> Estado del modelo DBSCAN, hiperparámetros y métricas
- GET  /api/train/status  -> Estado en vivo del entrenamiento y logs
- GET  /api/plots/png     -> Imagen PNG generada por matplotlib (reports/graficas_dbscan.png)
- POST /api/predict       -> Sintetiza un pedido sobre {"texto": "..."}
- POST /api/train/start   -> Entrena DBSCAN con nuevos hiperparámetros en segundo plano
- GET  /leiden           -> Interfaz del modelo Leiden y métricas del pipeline
- GET  /api/leiden/...   -> Estado, métricas, ejemplos y progreso de reentrenamiento
- POST /api/leiden/...   -> Análisis de pedidos y reentrenamiento del pipeline
"""

import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dbscan_model import SintetizadorPedidosDBSCAN
from src.kmeans_service import KMeansService
from src.leiden_service import LeidenService
from src.train_dbscan import cargar_textos_sin_etiquetas

UI_HTML_PATH = os.path.join(CURRENT_DIR, "ui", "index.html")
KMEANS_UI_HTML_PATH = os.path.join(CURRENT_DIR, "ui", "kmeans.html")
LEIDEN_UI_HTML_PATH = os.path.join(CURRENT_DIR, "ui", "leiden.html")
ONTOLOGY_PATH = os.path.join(PROJECT_ROOT, "data", "menu_ontology.json")
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", "dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "dbscan_modelo.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "dbscan_metrics.json")
PNG_PLOT_PATH = os.path.join(PROJECT_ROOT, "reports", "graficas_dbscan.png")
class DBSCANService:
    """Gestiona el modelo DBSCAN en memoria, inferencia y entrenamiento en vivo."""

    def __init__(self) -> None:
        self.model: Optional[SintetizadorPedidosDBSCAN] = None
        self.load_error: Optional[str] = None
        self._lock = threading.Lock()
        self._train_state: Dict[str, Any] = self._default_train_state()
        self._load_or_bootstrap()

    def _default_train_state(self) -> Dict[str, Any]:
        return {
            "running": False,
            "stage": "idle",
            "stage_label": "Listo para entrenar DBSCAN",
            "active_node": "idle",
            "progress_pct": 0.0,
            "eps_config": 0.42,
            "min_samples_config": 6,
            "max_features_config": 1000,
            "ngram_max_config": 2,
            "sweep_history": [],
            "logs": [],
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._train_state["logs"].append(f"[{ts}] {msg}")
            self._train_state["logs"] = self._train_state["logs"][-80:]

    def _load_or_bootstrap(self) -> None:
        try:
            if os.path.exists(MODEL_PATH):
                self.model = SintetizadorPedidosDBSCAN.cargar(MODEL_PATH)
                self.load_error = None
                if not os.path.exists(PNG_PLOT_PATH):
                    self.model.generar_graficas_png(PNG_PLOT_PATH)
                self._sync_train_state_from_model()
            else:
                self.model = None
                self.load_error = "Aún no existe models/dbscan_modelo.joblib. Entrena desde la pestaña Entrenamiento o ejecuta python src/train_dbscan.py."
        except Exception as exc:
            self.model = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    def _sync_train_state_from_model(self) -> None:
        if self.model is None:
            return
        m = self.model.metrics
        hp = m.get("hyperparams", {})
        with self._lock:
            self._train_state["eps_config"] = hp.get("eps", 0.42)
            self._train_state["min_samples_config"] = hp.get("min_samples", 6)
            self._train_state["max_features_config"] = hp.get("max_features", 1000)
            self._train_state["ngram_max_config"] = hp.get("ngram_max", 2)
            self._train_state["sweep_history"] = m.get("eps_sweep", [])
            self._train_state["stage"] = "done"
            self._train_state["stage_label"] = "Modelo DBSCAN entrenado y cargado"
            self._train_state["active_node"] = "done"
            self._train_state["progress_pct"] = 100.0
            self._train_state["finished_at"] = m.get("trained_at")

    def get_status(self) -> Dict[str, Any]:
        if self.model is not None:
            return {
                "model_loaded": True,
                "engine": f"DBSCAN (eps={self.model.eps}, min={self.model.min_samples}, cosine)",
                "load_error": None,
                "has_png": os.path.exists(PNG_PLOT_PATH),
                "metrics": self.model.metrics,
            }
        return {
            "model_loaded": False,
            "engine": "DBSCAN no entrenado",
            "load_error": self.load_error,
            "has_png": False,
            "metrics": None,
        }

    def get_training_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._train_state)

    def predict(self, texto: str) -> Dict[str, Any]:
        if self.model is None:
            return {
                "ok": False,
                "error": self.load_error or "El modelo DBSCAN no está cargado.",
            }
        return self.model.procesar_mensaje(texto)

    def start_training(
        self,
        eps: float = 0.42,
        min_samples: int = 4,
        max_features: int = 800,
        ngram_max: int = 2,
    ) -> Dict[str, Any]:
        eps = max(0.05, min(0.95, float(eps)))
        min_samples = max(2, min(30, int(min_samples)))
        max_features = max(100, min(5000, int(max_features)))
        ngram_max = 1 if int(ngram_max) <= 1 else 2

        with self._lock:
            if self._train_state["running"]:
                return {"ok": False, "error": "Ya hay un entrenamiento de DBSCAN en curso."}
            self._train_state = self._default_train_state()
            self._train_state.update(
                {
                    "running": True,
                    "stage": "segmentacion",
                    "stage_label": "Iniciando pipeline no supervisado DBSCAN...",
                    "active_node": "corpus",
                    "eps_config": eps,
                    "min_samples_config": min_samples,
                    "max_features_config": max_features,
                    "ngram_max_config": ngram_max,
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )

        worker = threading.Thread(
            target=self._run_training_worker,
            args=(eps, min_samples, max_features, ngram_max),
            daemon=True,
        )
        worker.start()
        return {"ok": True, "status": self.get_training_status()}

    def _run_training_worker(
        self,
        eps: float,
        min_samples: int,
        max_features: int,
        ngram_max: int,
    ) -> None:
        try:
            self._log(
                f"Iniciando DBSCAN sobre data/dataset/*.json | eps={eps}, min_samples={min_samples}, "
                f"max_features={max_features}, ngram=(1,{ngram_max}), metric=cosine"
            )
            with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
                ontologia = json.load(f)
            mensajes = cargar_textos_sin_etiquetas(DATASET_DIR)

            modelo = SintetizadorPedidosDBSCAN(
                ontologia=ontologia,
                eps=eps,
                min_samples=min_samples,
                max_features=max_features,
                ngram_max=ngram_max,
            )

            def on_progress(etapa: str, msg: str, pct: float, extra: Optional[Dict[str, Any]] = None):
                self._log(msg)
                with self._lock:
                    self._train_state["stage"] = etapa
                    self._train_state["stage_label"] = msg
                    self._train_state["active_node"] = etapa
                    self._train_state["progress_pct"] = round(pct, 1)
                    if extra and "sweep_point" in extra:
                        self._train_state["sweep_history"].append(extra["sweep_point"])
                # Pequeña pausa visual para observar el flujo de nodos en vivo
                time.sleep(0.12)

            metricas = modelo.entrenar(mensajes, callback=on_progress)
            metricas["dataset_source"] = "data/dataset/train.json + val.json (solo texto, sin etiquetas)"
            modelo.guardar(MODEL_PATH, METRICS_PATH)
            modelo.generar_graficas_png(PNG_PLOT_PATH)

            self.model = modelo
            self.load_error = None
            self._log(
                f"Modelo guardado en models/dbscan_modelo.joblib | "
                f"Clústeres={metricas['n_clusters']} | Silhouette={metricas['silhouette_score']} | "
                f"Ruido={metricas['noise_pct']}%"
            )

            with self._lock:
                self._train_state["running"] = False
                self._train_state["stage"] = "done"
                self._train_state["stage_label"] = "Entrenamiento DBSCAN completado"
                self._train_state["active_node"] = "done"
                self._train_state["progress_pct"] = 100.0
                self._train_state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            self._log(f"ERROR: {err}")
            with self._lock:
                self._train_state["running"] = False
                self._train_state["stage"] = "error"
                self._train_state["stage_label"] = "Error durante el entrenamiento"
                self._train_state["active_node"] = "error"
                self._train_state["error"] = err


def build_comparison_payload(
    service: DBSCANService,
    kmeans_service: KMeansService,
    leiden_service: Optional[LeidenService],
) -> Dict[str, Any]:
    """Consolida métricas comparables de DBSCAN, K-Means y Leiden en un solo payload."""
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

    # 1. DBSCAN (romane-camilo)
    db_status = service.get_status()
    db_m = db_status.get("metrics") or {}
    db_entry = {
        "id": "dbscan",
        "name": "DBSCAN (Densidad)",
        "branch": "romane-camilo",
        "ready": bool(db_status.get("model_loaded")),
        "vectorization": "TF-IDF (1,2) · Cláusulas",
        "metric_space": "Distancia Coseno",
        "samples": db_m.get("total_clauses"),
        "n_clusters": db_m.get("n_clusters"),
        "silhouette": db_m.get("silhouette_score"),
        "davies_bouldin": db_m.get("davies_bouldin_index"),
        "calinski_harabasz": db_m.get("calinski_harabasz_index"),
        "noise_pct": db_m.get("noise_pct"),
        "extra_label": "Reducción lectura / Densidad mediana",
        "extra_value": (
            f"{db_m.get('avg_text_reduction_pct', '—')}% · "
            f"ρ_med={(db_m.get('density_stats') or {}).get('median', '—')}"
        ),
        "error": db_status.get("load_error"),
    }

    # 2. K-Means (ricardo-alex)
    km_status = kmeans_service.get_status()
    if (
        km_status.get("ok")
        and not km_status.get("trained")
        and not km_status.get("training")
        and not km_status.get("error")
    ):
        kmeans_service.start_training()
        km_status = kmeans_service.get_status()

    km_m = km_status.get("model") or {}
    km_db = None
    km_ch = None
    if kmeans_service.artifacts is not None:
        try:
            coords = kmeans_service.artifacts.coords_3d
            lbls = kmeans_service.artifacts.labels
            if len(set(lbls)) >= 2:
                km_db = round(float(davies_bouldin_score(coords, lbls)), 4)
                km_ch = round(float(calinski_harabasz_score(coords, lbls)), 2)
        except Exception:
            pass

    km_entry = {
        "id": "kmeans",
        "name": "k-Means (Particiones)",
        "branch": "ricardo-alex",
        "ready": bool(km_status.get("trained")),
        "training": bool(km_status.get("training")),
        "vectorization": "TF-IDF + SVD 3D · Mensajes",
        "metric_space": "Euclidiana (L2 norm)",
        "samples": (km_status.get("dataset") or {}).get("valid"),
        "n_clusters": km_m.get("best_k"),
        "silhouette": round(float(km_m["silhouette"]), 4) if km_m.get("silhouette") is not None else None,
        "davies_bouldin": km_db,
        "calinski_harabasz": km_ch,
        "noise_pct": 0.0 if km_status.get("trained") else None,
        "extra_label": "Inercia (SSE)",
        "extra_value": f"{km_m['inertia']:.1f}" if km_m.get("inertia") is not None else "Entrenando...",
        "error": km_status.get("error"),
    }

    # 3. Leiden (jhoan-franklin)
    ld_status = leiden_service.get_status() if leiden_service is not None else {"model_loaded": False, "load_error": "No inicializado"}
    ld_payload = leiden_service.get_metrics() if leiden_service is not None else {}
    ld_metrics = ld_payload.get("metrics") or {}
    best_ld = ld_metrics.get("best_leiden") or {}
    lof_info = ld_metrics.get("lof") or {}
    ld_docs = ld_metrics.get("corpus_documents")
    ld_noise_pct = None
    if isinstance(lof_info.get("outlier_pct"), (int, float)):
        ld_noise_pct = round(float(lof_info["outlier_pct"]), 2)
    elif isinstance(lof_info.get("n_outliers"), (int, float)) and ld_docs:
        ld_noise_pct = round((float(lof_info["n_outliers"]) / float(ld_docs)) * 100.0, 2)

    ld_entry = {
        "id": "leiden",
        "name": "Leiden (Grafos k-NN + UMAP)",
        "branch": "jhoan-franklin",
        "ready": bool(ld_status.get("model_loaded") or best_ld),
        "vectorization": "PPMI+SVD + Estructurales + UMAP",
        "metric_space": "Grafo k-NN + Coseno",
        "samples": ld_docs,
        "n_clusters": best_ld.get("n_clusters"),
        "silhouette": best_ld.get("silhouette_cosine"),
        "davies_bouldin": best_ld.get("davies_bouldin"),
        "calinski_harabasz": best_ld.get("calinski_harabasz"),
        "noise_pct": ld_noise_pct,
        "extra_label": "Modularidad / Resolución",
        "extra_value": (
            f"Q={best_ld.get('modularity', '—')} (γ={best_ld.get('resolution', '—')})"
            if best_ld
            else "—"
        ),
        "error": ld_status.get("load_error"),
    }

    models = [db_entry, km_entry, ld_entry]

    def _best(key: str, higher_is_better: bool = True) -> Optional[Dict[str, Any]]:
        valid = [m for m in models if isinstance(m.get(key), (int, float))]
        if not valid:
            return None
        winner = max(valid, key=lambda m: m[key]) if higher_is_better else min(valid, key=lambda m: m[key])
        return {"id": winner["id"], "name": winner["name"], "value": winner[key]}

    return {
        "ok": True,
        "models": models,
        "winners": {
            "silhouette": _best("silhouette", True),
            "davies_bouldin": _best("davies_bouldin", False),
            "calinski_harabasz": _best("calinski_harabasz", True),
        },
    }


def create_handler(
    service: DBSCANService,
    kmeans_service: KMeansService,
    leiden_service: Optional[LeidenService] = None,
):
    class DBSCANUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            sys.stdout.write(f"[WEB] {self.address_string()} - {format % args}\n")

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/leiden":
                if not os.path.exists(LEIDEN_UI_HTML_PATH):
                    self.send_error(404, "No se encontró src/ui/leiden.html")
                    return
                with open(LEIDEN_UI_HTML_PATH, "rb") as f:
                    html = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/kmeans":
                if not os.path.exists(KMEANS_UI_HTML_PATH):
                    self.send_error(404, "No se encontró src/ui/kmeans.html")
                    return
                with open(KMEANS_UI_HTML_PATH, "rb") as f:
                    html = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path in ("/", "/index.html"):
                if not os.path.exists(UI_HTML_PATH):
                    self.send_error(404, "No se encontró src/ui/index.html")
                    return
                with open(UI_HTML_PATH, "rb") as f:
                    html = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/comparison":
                self._send_json(build_comparison_payload(service, kmeans_service, leiden_service))
                return

            if path == "/api/status":
                self._send_json(service.get_status())
                return

            if path == "/api/leiden/status":
                if leiden_service is None:
                    self._send_json({"model_loaded": False, "load_error": "Servicio Leiden no inicializado"}, 503)
                    return
                self._send_json(leiden_service.get_status())
                return

            if path == "/api/leiden/metrics":
                if leiden_service is None:
                    self._send_json({"ok": False, "error": "Servicio Leiden no inicializado"}, 503)
                    return
                self._send_json(leiden_service.get_metrics())
                return

            if path == "/api/leiden/examples":
                if leiden_service is None:
                    self._send_json({"ok": False, "error": "Servicio Leiden no inicializado"}, 503)
                    return
                self._send_json(leiden_service.get_examples())
                return

            if path == "/api/leiden/train/status":
                if leiden_service is None:
                    self._send_json({"ok": False, "error": "Servicio Leiden no inicializado"}, 503)
                    return
                self._send_json(leiden_service.get_training_status())
                return

            if path == "/api/kmeans/status":
                status = kmeans_service.get_status()
                should_start = (
                    status.get("ok")
                    and not status.get("trained")
                    and not status.get("training")
                    and not status.get("error")
                )
                if should_start:
                    kmeans_service.start_training()
                    status = kmeans_service.get_status()
                self._send_json(status)
                return

            if path == "/api/train/status":
                self._send_json(service.get_training_status())
                return

            if path == "/api/plots/png":
                if not os.path.exists(PNG_PLOT_PATH):
                    self.send_error(404, "Gráfica PNG no generada aún")
                    return
                with open(PNG_PLOT_PATH, "rb") as f:
                    img = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(img)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(img)
                return

            self.send_error(404, "Ruta no encontrada")

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            content_len = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json({"ok": False, "error": "JSON inválido"}, status=400)
                return

            if path == "/api/predict":
                texto = str(data.get("texto", "")).strip()
                if not texto:
                    self._send_json({"ok": False, "error": "Ingresa un mensaje para analizar."}, status=400)
                    return
                res = service.predict(texto)
                self._send_json(res, status=200 if res.get("ok") else 503)
                return

            if path == "/api/leiden/analyze":
                if leiden_service is None:
                    self._send_json({"ok": False, "error": "Servicio Leiden no inicializado"}, 503)
                    return
                texto = str(data.get("texto", "")).strip()
                example_id = str(data.get("example_id", "")).strip() or None
                try:
                    result = leiden_service.analyze(texto or None, example_id)
                except Exception as exc:
                    result = {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                self._send_json(result, status=200 if result.get("ok") else 503)
                return

            if path == "/api/leiden/train/start":
                if leiden_service is None:
                    self._send_json({"ok": False, "error": "Servicio Leiden no inicializado"}, 503)
                    return
                result = leiden_service.start_training()
                self._send_json(result, status=200 if result.get("ok") else 409)
                return

            if path == "/api/train/start":
                res = service.start_training(
                    eps=float(data.get("eps", 0.42)),
                    min_samples=int(data.get("min_samples", 6)),
                    max_features=int(data.get("max_features", 1000)),
                    ngram_max=int(data.get("ngram_max", 2)),
                )
                self._send_json(res, status=200 if res.get("ok") else 409)
                return

            if path == "/api/compare/predict":
                texto = str(data.get("texto", "")).strip()
                if not texto:
                    self._send_json({"ok": False, "error": "Ingresa un mensaje para comparar."}, status=400)
                    return
                res_db = service.predict(texto)
                res_km = kmeans_service.analyze(texto)
                if leiden_service is not None:
                    try:
                        res_ld = leiden_service.analyze(texto, None)
                    except Exception as exc:
                        res_ld = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                else:
                    res_ld = {"ok": False, "error": "Leiden no inicializado"}
                self._send_json(
                    {
                        "ok": True,
                        "texto": texto,
                        "dbscan": res_db,
                        "kmeans": res_km,
                        "leiden": res_ld,
                    }
                )
                return

            if path == "/api/kmeans/train":
                result = kmeans_service.start_training()
                self._send_json(result, status=200 if result.get("ok") else 409)
                return

            if path == "/api/kmeans/analyze":
                text = str(data.get("texto", "")).strip()
                if not text:
                    self._send_json({"ok": False, "error": "Escribe un mensaje para analizar."}, status=400)
                    return
                result = kmeans_service.analyze(text)
                self._send_json(result, status=200 if result.get("ok") else 503)
                return

            self.send_error(404, "Ruta no encontrada")

    return DBSCANUIHandler


def launch_web_ui(
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    service = DBSCANService()
    kmeans_service = KMeansService()
    leiden_service = LeidenService()
    server = ThreadingHTTPServer(
        (host, port),
        create_handler(service, kmeans_service, leiden_service),
    )
    url = f"http://{host}:{port}"
    print(f"Servidor DBSCAN activo en {url}")
    print("Presiona Ctrl+C para detener el servidor.")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        server.server_close()


if __name__ == "__main__":
    launch_web_ui()
