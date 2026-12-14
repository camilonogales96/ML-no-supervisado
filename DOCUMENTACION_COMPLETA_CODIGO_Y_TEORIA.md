# Documentación Completa: Arquitectura de Código, Modelos, Pestañas y Fundamento Teórico

Guía integral del proyecto **`Gestor de Pedidos · No Supervisado`**. Describe qué hace cada archivo en `src/`, dónde vive el código de cada modelo y ruta HTTP, el significado de todos los textos, títulos, métricas y controles de la interfaz web, y la explicación teórica de cada pestaña, subpestaña y de la comparativa.

---

## 1. Mapa de Archivos del Proyecto (`src/`)

| Archivo | Líneas | Qué hace en el sistema | Funciones / Clases principales |
| :--- | :--- | :--- | :--- |
| [`src/main.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/main.py) | 37 | Punto de entrada CLI del proyecto. Parsea `--host`, `--port` (`8001` por defecto), `--train` y `--no-browser`, lanza opcionalmente el entrenamiento de DBSCAN y arranca el servidor web. | `main` (`L22–L33`) |
| [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py) | 621 | Servidor HTTP multihilo en Python puro (`ThreadingHTTPServer`). Sirve la interfaz HTML, gestiona `DBSCANService`, consolida la comparativa y enruta todas las peticiones `/api/*`. | `DBSCANService` (`L44–L240`), `build_comparison_payload` (`L243–L367`), `create_handler` (`L370–L592`), `DBSCANUIHandler` (`L375–L590`), `launch_web_ui` (`L595–L617`) |
| [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html) | 1,623 | Interfaz web unificada (HTML + CSS + JS) con las 4 pestañas (`1. DBSCAN`, `2. k-Means`, `3. Leiden`, `4. Comparativa`), sus subpestañas, gráficas SVG/Canvas y comunicación `fetch` con la API. | Pestañas `L392–L845`, lógica JS `L860–L1623` |
| [`src/dbscan_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/dbscan_model.py) | 1,496 | Implementación completa del pipeline **DBSCAN** por cláusulas: normalización, Levenshtein, segmentación, TF-IDF + coseno, barrido `eps`, UMAP 2D + topología radial, perfilado contra menú, síntesis de comanda y exportación PNG. | `normalizar_texto` (`L86–L93`), `distancia_levenshtein` (`L96–L112`), `segmentar_en_clausulas` (`L284–L324`), `SintetizadorPedidosDBSCAN` (`L327–L1496`) |
| [`src/train_dbscan.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/train_dbscan.py) | 104 | Script CLI para entrenar DBSCAN sin etiquetas leyendo únicamente `texto` de `data/dataset/train.json` y `val.json`, guardar `.joblib` / `.json` y generar `reports/graficas_dbscan.png`. | `cargar_textos_sin_etiquetas` (`L22–L39`), `entrenar_desde_cli` (`L42–L88`) |
| [`src/kmeans_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_model.py) | 758 | Pipeline completo **k-Means**: carga y limpieza de dataset, TF-IDF, SVD 3D, barrido `k=3..6`, comparación interna (k-Means vs Jerárquico vs DBSCAN), inferencia y extractor de ítems `DirectOrderExtractor`. | `load_and_clean_dataset` (`L99–L164`), `_run_model_comparison` (`L182–L278`), `train_unsupervised_pipeline` (`L280–L392`), `analyze_message_unsupervised` (`L394–L435`), `DirectOrderExtractor` (`L437–L757`) |
| [`src/kmeans_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_service.py) | 189 | Adaptador web con hilo en segundo plano (`KMeansService`) para entrenar y consultar k-Means desde la UI sin bloquear peticiones HTTP. | `KMeansService` (`L9–L189`), `start_training` (`L35–L47`), `get_status` (`L63–L122`), `analyze` (`L124–L189`) |
| [`src/leiden_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/leiden_service.py) | 708 | Servicio web de **Leiden**: carga artefactos preentrenados, ejecuta análisis de un mensaje nuevo en el pipeline completo (limpieza → PPMI/FastText → AE/UMAP → grafo k-NN + GMM + LOF → comanda) y orquesta el reentrenamiento de Fases 1–6. | `LeidenService` (`L48–L708`), `analyze` (`L200–L353`), `get_metrics` (`L355–L479`), `_run_training_worker` (`L638–L708`) |
| [`src/dataset_generator.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/dataset_generator.py) | 215 | Generador sintético de corpus de pedidos de restaurante con variaciones de cortesía, cantidades y errores de tipeo simulados. | `_inyectar_error_tipeo` (`L98–L109`), `generar_corpus` (`L112–L207`) |
| [`src/data_prep.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/data_prep.py) | 226 | Preparación de datos crudos para el pipeline Leiden: carga registros, construye casos atípicos (*outliers*) y exporta datasets limpios. | `build_outliers` (`L24–L113`), `load_raw_records` (`L116–L168`), `prepare_and_save` (`L171–L220`) |
| [`src/eda.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/eda.py) | 189 | Análisis exploratorio de datos (EDA): longitud de mensajes, ley de Zipf y comparación de geometría coseno vs. euclidiana. | `compute_corpus_stats` (`L27–L54`), `plot_zipf_and_top_terms` (`L75–L100`), `run_eda` (`L148–L182`) |
| [`src/preprocessing/text_cleaner.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/preprocessing/text_cleaner.py) | 123 | Limpieza léxica para Leiden: remoción de acentos, singularización ligera y tokenización sin *stopwords* de dominio. | `strip_accents` (`L51–L60`), `light_singularize` (`L63–L84`), `tokenize_and_clean` (`L87–L123`) |
| [`src/vectorization/ppmi_svd.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/ppmi_svd.py) | 136 | Vectorizador **PPMI + SVD**: construye matriz de coocurrencia palabra-palabra con información mutua positiva y la comprime mediante SVD. | `PPMISVDVectorizer` (`L14–L136`) |
| [`src/vectorization/fasttext_scratch.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/fasttext_scratch.py) | 274 | Implementación desde cero de **FastText Skip-Gram** con n-gramas de caracteres (*subwords*) y hashing para tolerar errores tipográficos. | `FastTextSkipGramModel` (`L35–L84`), `FastTextScratchVectorizer` (`L87–L274`) |
| [`src/vectorization/structural_features.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/structural_features.py) | 175 | Extractor de **señales estructurales** (conteo de tokens, números, signos, coincidencias con ontología del menú). | `StructuralFeatureExtractor` (`L21–L175`) |
| [`src/vectorization/run_vectorization.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/run_vectorization.py) | 107 | Script ejecutable de Fase 2 para generar y guardar las representaciones vectoriales de Leiden. | `main` (`L25–L103`) |
| [`src/reduction/denoising_ae.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/reduction/denoising_ae.py) | 90 | Red neuronal **Denoising Autoencoder** (PyTorch) que aprende un espacio latente robusto inyectando ruido a la entrada. | `DenoisingAutoencoder` (`L15–L45`), `train_denoising_autoencoder` (`L48–L90`) |
| [`src/reduction/umap_reducer.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/reduction/umap_reducer.py) | 69 | Reducción no lineal **UMAP** (a 12D para clustering y 2D para mapa visual) y medición de estabilidad entre semillas. | `reduce_umap` (`L16–L33`), `measure_umap_seed_stability` (`L36–L69`) |
| [`src/clustering/leiden_knn.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/leiden_knn.py) | 91 | Construcción del **grafo k-NN** con `igraph`, ejecución del algoritmo **Leiden** y barrido de parámetro de resolución `γ`. | `build_knn_igraph` (`L13–L36`), `run_leiden` (`L39–L63`), `sweep_leiden_resolutions` (`L66–L91`) |
| [`src/clustering/gmm_clusterer.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/gmm_clusterer.py) | 50 | Modelo complementario de mezcla gaussiana (**GMM**) con cálculo de probabilidades suaves, **BIC** y **AIC** para barrido de `k`. | `fit_gmm` (`L12–L35`), `sweep_gmm_k` (`L38–L50`) |
| [`src/clustering/lof_outliers.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/lof_outliers.py) | 50 | Detector de anomalías **Local Outlier Factor (LOF)** para aislar pedidos atípicos y cruzar su intersección con comunidades. | `detect_outliers_lof` (`L12–L35`), `compute_cluster_outlier_intersection` (`L38–L50`) |
| [`src/clustering/run_clustering.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/run_clustering.py) | 184 | Script ejecutable de Fase 3–5 de Leiden (reducción, grafo k-NN + Leiden, GMM y LOF) con métricas intrínsecas. | `safe_intrinsic_metrics` (`L28–L36`), `main` (`L39–L180`) |
| [`src/clustering/train_inference.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/train_inference.py) | 97 | Entrena y persiste los modelos de inferencia para clasificar mensajes nuevos dentro del espacio de Leiden. | `main` (`L28–L93`) |
| [`src/evaluation/metrics.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/evaluation/metrics.py) | 157 | Métricas avanzadas de evaluación: Silhouette, Davies-Bouldin, Calinski-Harabasz, palabras clave **Log-Odds**, coherencia **NPMI** y estabilidad **Bootstrap ARI**. | `compute_intrinsic_metrics` (`L18–L32`), `extract_cluster_keywords_log_odds` (`L35–L68`), `compute_npmi_coherence` (`L71–L118`), `bootstrap_stability_ari` (`L121–L157`) |
| [`src/evaluation/run_evaluation.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/evaluation/run_evaluation.py) | 232 | Script de Fase 6: ejecuta estudio de **ablación** entre configuraciones, exporta `reports/ablation_table.csv` y gráficas. | `evaluate_config` (`L38–L78`), `plot_sweeps_and_ablation` (`L81–L129`), `main` (`L132–L228`) |

---

## 2. Dónde Está Cada Modelo y Cómo se Conecta (Frontend ↔ HTTP ↔ Backend)

### 2.1 Modelo 1: DBSCAN (Basado en Densidad por Cláusulas)
* **Frontend:** `#sec-dbscan` ([`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L392-L547)), funciones JS `loadDBSCANStatus`, `analyzeDBSCAN`, `renderDBSCANDashboard`, `renderDensityClusterScatter`, `renderDensityTopologyScatter`, `renderClustersSummary`, `startDBSCANTrain`, `pollDBSCANTrain`.
* **Rutas HTTP en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py):**
  * `GET /api/status` (`L432`), `GET /api/train/status` (`L478`), `GET /api/plots/png` (`L482`), `POST /api/predict` (`L508`), `POST /api/train/start` (`L541`).
* **Lógica del modelo en [`src/dbscan_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/dbscan_model.py):**
  * Segmentación de mensajes en cláusulas (`L284–L324`) → TF-IDF (`L616–L623`) → Curva *k-Distance* (`L626–L636`) → Barrido `eps` (`L639–L689`) → Ajuste `DBSCAN(metric='cosine')` (`L692–L698`) → Perfilado contra el catálogo (`L767–L809`) → Proyección UMAP 2D + topología radial (`L831–L1040`) → Inferencia y síntesis de comanda (`L1156–L1297`).

### 2.2 Modelo 2: k-Means (Particional por Centroides en Mensaje Completo)
* **Frontend:** `#sec-kmeans` ([`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L548-L677)), funciones JS `loadKMeansStatus`, `renderKMeansDashboard`, `drawKMeansScatter`, `renderKMeansExplorer`, `analyzeKMeans`.
* **Rutas HTTP en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py):**
  * `GET /api/kmeans/status` (`L464`), `POST /api/kmeans/train` (`L576`), `POST /api/kmeans/analyze` (`L581`).
* **Lógica del modelo:** [`src/kmeans_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_service.py) delega en [`src/kmeans_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_model.py): limpieza de nulos/duplicados (`L99–L164`), TF-IDF + SVD 3D + barrido `k=3..6` (`L280–L392`), comparación muestral contra Jerárquico y DBSCAN (`L182–L278`), inferencia por centroide más cercano (`L394–L435`) y extracción de ítems (`L437–L757`).

### 2.3 Modelo 3: Leiden (Comunidades en Grafo k-NN + GMM + LOF)
* **Frontend:** `#sec-leiden` ([`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L678-L810)), funciones JS `loadLeidenAll`, `renderLeidenDashboard`, `drawLeidenUmap`, `renderLeidenLofDonut`, `renderLeidenAblationBars`, `analyzeLeiden`, `pollLeidenTrain`.
* **Rutas HTTP en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py):**
  * `GET /api/leiden/status` (`L436`), `GET /api/leiden/metrics` (`L443`), `GET /api/leiden/examples` (`L450`), `GET /api/leiden/train/status` (`L457`), `POST /api/leiden/analyze` (`L517`), `POST /api/leiden/train/start` (`L533`).
* **Lógica del modelo:** [`src/leiden_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/leiden_service.py) coordina los módulos de `src/preprocessing/`, `src/vectorization/`, `src/reduction/`, `src/clustering/` y `src/evaluation/`.

### 2.4 Pestaña 4: Comparativa Consolidada
* **Frontend:** `#sec-comparativa` ([`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L811-L845)), funciones JS `renderCompareBars`, `loadComparison`, `runLiveComparison`.
* **Rutas HTTP en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py):** `GET /api/comparison` (`L428`) y `POST /api/compare/predict` (`L551`), respaldadas por `build_comparison_payload` (`L243–L367`).

---

## 3. Explicación Teórica de Cada Pestaña, Subpestaña y la Comparativa

### 3.1 Pestaña `1. DBSCAN` (*Density-Based Spatial Clustering of Applications with Noise*)
* **Teoría base:** A diferencia de los métodos particionales, DBSCAN **no requiere fijar el número de clústeres `k` de antemano**. Agrupa puntos que forman regiones de alta densidad en el espacio vectorial coseno (distancia `1 - similitud_coseno`) y etiqueta automáticamente como **Ruido (`-1`)** los puntos aislados en zonas de baja densidad. Al operar sobre **cláusulas cortas**, separa naturalmente frases repetitivas de cortesía (`"hola"`, `"muchas gracias"`) de cláusulas de pedido (`"doble porción de papas"`) y consultas atípicas (`-1`).
* **Subpestaña `Analizador` (`#dbscan-analizador`, `L404–L452`):**
  * Segmenta el texto del cliente en cláusulas, corrige errores tipográficos con distancia de Levenshtein, asigna cada cláusula al punto *Core* más cercano dentro del radio `eps`, filtra la cortesía y construye la **`COMANDA`** y el **`Contrato JSON del Pedido`**.
  * Muestra **`Reducción de lectura`** (porcentaje de texto irrelevante eliminado para el cocinero/cajero) y **`Latencia`** (`ms`).
  * Desglosa **`Cláusulas Asignadas por DBSCAN`**: `Verde=Pedido · Azul=Cortesía · Ámbar=Ruido (-1)`.
* **Subpestaña `Dataset y Modelo` (`#dbscan-metricas`, `L453–L520`):**
  * **6 KPIs:** `Cláusulas Corpus`, `Clústeres DBSCAN` (`producto` vs `cortesía`), `Silhouette Score` (coseno), `Davies-Bouldin`, `Ruido (-1)` y `Reducción Lectura`.
  * **`Agrupaciones de Puntos por Densidad (Clústeres DBSCAN + Halos)`:** proyecta con `UMAP 2D (coseno)` y separa espacialmente la **`★ ZONA PEDIDOS (COMANDA)`** (halos continuos) de la **`ZONA CORTESÍA / SALUDOS`** (halos punteados) y el `Ruido (-1)` exterior (`×`). Permite identificar qué clústeres generan comandas reales.
  * **`Mapa de Topología por Densidad (Core vs. Borde vs. Ruido)`:** muestra la estructura métrica interna de DBSCAN: **`Core`** (verde sólido en el interior de densidad `ρ ≥ min_samples`), **`Borde`** (aro azul en el perímetro `eps`) y **`Ruido (-1)`** (`×` rojo fuera de todos los bordes).
  * **`Composición de Puntos DBSCAN (Core / Borde / Ruido)`:** proporción exacta de puntos núcleo, frontera y atípicos.
  * **`Perfil de Densidad Ordenada (Umbral min_samples)`:** ordena todas las cláusulas por su número de vecinos `ρ` dentro de `eps`; la línea roja horizontal en `min_samples` divide el régimen de ruido/borde del régimen denso (*Core*).
  * **`Curva k-Distance (Selección del radio eps)`:** ordena la distancia al `k`-ésimo vecino (`k = min_samples`). El "codo" donde la pendiente crece bruscamente justifica el valor óptimo de `eps` (por ejemplo `0.37`).
  * **`Sensibilidad a eps (Silhouette Score vs. % Ruido)`:** evalúa el equilibrio entre cohesión/separación (`Silhouette ↑`) y pérdida de cobertura (`% Ruido ↓`) a lo largo de varios radios `eps`.
  * **`Top Clústeres Descubiertos · Asociados a Comanda vs. Cortesía`:** barras y tabla con filtros (**`★ Comanda + Cortesía`**, **`Solo Pedidos (Comanda)`**, **`Solo Cortesía`**) para inspeccionar qué producto del menú y qué términos TF-IDF dominan cada agrupación.
  * **`Panel Matplotlib Exportado (reports/graficas_dbscan.png)`:** resumen gráfico estático descargable.
* **Subpestaña `Entrenamiento` (`#dbscan-entrenamiento`, `L521–L547`):**
  * Permite ajustar `Radio eps (coseno)`, `min_samples`, `Vocabulario TF-IDF` y `N-gramas` (`Unigramas + Bigramas (1, 2)` o `Solo Unigramas (1, 1)`), reentrenar en segundo plano y observar el grafo de flujo, las curvas de barrido en vivo y el registro (`logs`).

### 3.2 Pestaña `2. k-Means`
* **Teoría base:** Algoritmo particional basado en **centroides** (`C₀..Cₖ`). Divide todo el corpus de mensajes completos en exactamente `k` particiones esféricas minimizando la suma de distancias cuadradas internas (**Inercia / SSE**). Como `k` no es conocido en aprendizaje no supervisado, realiza un **barrido `k=3..6`** y selecciona automáticamente el `k` con mayor **Silhouette Score**.
* **Subpestaña `Analizador` (`#kmeans-analizador`, `L558–L607`):**
  * Permite probar un texto libre o seleccionar un **`Registro del dataset`**. Asigna el mensaje al centroide `Cᵢ` con mayor similitud coseno, muestra términos clave y ejemplos cercanos de ese clúster, y extrae la comanda mediante `DirectOrderExtractor`.
* **Subpestaña `Dataset y Modelo` (`#kmeans-metricas`, `L608–L658`):**
  * **6 KPIs:** `Registros Cargados`, `Nulos / Duplicados`, `Registros Válidos`, `Mejor k (Silueta)`, `Silhouette Score` e `Inercia (SSE)`.
  * **`Proyección SVD de Mensajes y Centroides k-Means`:** visualización interactiva en **`Vista 3D`** (rotatoria) y **`Vista 2D`** usando los 3 primeros componentes de `TruncatedSVD`, marcando los centroides `C₀..Cₖ` como cuadrados.
  * **`Evaluación de k (Silueta vs. Inercia para k=3..6)`:** gráfica combinada de codo (Inercia SSE en rojo) y Silhouette (azul) para justificar el número óptimo de clústeres `k`.
  * **`Distribución de Mensajes por Clúster`:** porcentaje y cantidad de mensajes asignados a cada centroide.
  * **`Comparación Interna en Muestra (k-Means vs Jerárquico vs DBSCAN)`:** contrasta en una muestra si la partición coincide con clustering jerárquico (Ward) y DBSCAN mediante el índice **ARI vs k-Means**.
  * **`Explorador de Registros del Dataset (k-Means)`:** tabla filtrable por clúster y texto para auditar registros individuales y sus comandas.
* **Subpestaña `Entrenamiento` (`#kmeans-entrenamiento`, `L659–L677`):**
  * Ejecuta **`TF-IDF + SVD 3D + Barrido k=3..6`**, muestra el grafo del pipeline y la **`Tabla de Evaluación por k`** con `Silhouette` e `Inercia (SSE)` para cada `k`.

### 3.3 Pestaña `3. Leiden`
* **Teoría base:** Modela los pedidos como una **red de similitud (grafo k-NN)** en un espacio denso no lineal (combinando embeddings **PPMI+SVD**, **FastText**, características estructurales, reducción neuronal **Denoising Autoencoder** y **UMAP**). Sobre ese grafo, el algoritmo **Leiden** detecta comunidades maximizando la **Modularidad `Q`** garantizando comunidades bien conectadas. Se complementa con **GMM** (asignación probabilística suave) y **LOF** (detección de anomalías locales).
* **Subpestaña `Analizador` (`#leiden-analizador`, `L690–L745`):**
  * Muestra **`Tokens Preprocesados y Señales Estructurales`**, comunidad Leiden asignada, estado atípico **LOF**, **`Comanda Estructurada · Ítems Extraídos`**, **`Probabilidades GMM por Clúster`**, **`Palabras Clave (Log-Odds)`** y **`Vecinos Similares`**.
* **Subpestaña `Dataset y Modelo` (`#leiden-metricas`, `L746–L785`):**
  * **6 KPIs:** `Corpus sin Etiquetas`, `Comunidades Leiden` (`Resolución γ`), `Silhouette Coseno`, `Davies-Bouldin`, `Atípicos LOF` y `Modularidad / ARI`.
  * **`Proyección UMAP 2D · Comunidades Leiden`:** mapa no lineal de documentos coloreado por comunidad.
  * **`Composición LOF (Normal vs. Atípico)`:** proporción de *inliers* vs. *outliers*.
  * **`Barrido de Resolución Leiden (γ vs Modularidad y Silhouette)`** y **`Barrido GMM Complementario (k vs Silhouette Coseno)`:** justifican los hiperparámetros `γ` y `k`.
  * **3 gráficos + **`Tabla Completa de Ablación (reports/ablation_table.csv)`**:** comparan distintas configuraciones del pipeline en `Silhouette`, `Estabilidad Bootstrap ARI`, `Coherencia NPMI`, `Modularidad` y `BIC`.
* **Subpestaña `Entrenamiento` (`#leiden-entrenamiento`, `L786–L810`):**
  * Ejecuta las **Fases 1–6** (`Limpieza → PPMI/FastText → UMAP + Denoising AE → Grafo k-NN Leiden + GMM + LOF → Evaluación`), graficando en vivo la modularidad/clústeres de Leiden y el barrido **BIC / AIC** de GMM.

### 3.4 Pestaña `4. Comparativa` (`#sec-comparativa`, `L811–L845`)
* **Propósito teórico y práctico:** Unifica la evaluación intrínseca de los 3 paradigmas no supervisados (densidad = **DBSCAN**, centroides = **k-Means**, grafo/comunidades = **Leiden**) sobre criterios geométricos comparables, ya que al no haber etiquetas de entrenamiento no aplican métricas supervisadas de matriz de confusión.
* **Qué muestra:**
  * **KPIs ganadores (`#compWinnerKpis`):** identifica qué modelo lidera en `Silhouette ↑`, `Davies-Bouldin ↓` y `Calinski-Harabasz ↑`.
  * **4 Gráficas comparativas:** `Silhouette Score`, `Davies-Bouldin`, `Clústeres` y `% Ruido / Atípicos`.
  * **`Tabla Comparativa Consolidada`:** resumen numérico lado a lado.
  * **`Prueba Comparativa en Vivo (Mismo Mensaje en los 3 Modelos)`:** ejecuta simultáneamente el mismo texto de pedido en DBSCAN, k-Means y Leiden para comparar cómo segmentan, agrupan y generan la comanda.

---

## 4. Glosario de Textos, Parámetros, Métricas y Vocabulario Técnico

### 4.1 Vectorización y NLP
* **`Vocabulario TF-IDF`:** límite máximo de palabras/bigramas distintos que conserva `TfidfVectorizer` (ej. `1000`). Cada término se pondera multiplicando su frecuencia en la frase (**TF**) por la inversa de su frecuencia en el corpus (**IDF**), reduciendo el peso de palabras comunes y destacando palabras clave de productos.
* **`N-gramas` (`Unigramas + Bigramas (1, 2)` vs `Solo Unigramas (1, 1)`):** secuencias de `1` palabra (`"hamburguesa"`) o pares consecutivos de `2` palabras (`"aros cebolla"`, `"sin cebolla"`, `"por favor"`). Los bigramas capturan contexto y negaciones.
* **`Distancia de Levenshtein`:** número mínimo de ediciones (insertar, borrar o sustituir un carácter) para corregir errores tipográficos frente al menú (ej. `"hamburgesa"` → `"hamburguesa"`).
* **`Tokens Preprocesados` y `Señales Estructurales`:** palabras normalizadas tras limpieza léxica más atributos numéricos del texto (cantidad de palabras, dígitos, puntuación y coincidencias de menú).
* **`PPMI + SVD`:** *Positive Pointwise Mutual Information* mide qué tanto aparecen dos palabras juntas respecto al azar (truncando valores negativos a `0`) y SVD reduce esa matriz a vectores densos.
* **`FastText`:** embeddings que representan cada palabra como suma de sus n-gramas de caracteres (*subwords*), haciéndolo resistente a palabras raras o mal escritas.

### 4.2 Reducción Dimensional y Geometría
* **`TruncatedSVD` (`SVD 2D` / `SVD 3D`):** descomposición lineal en valores singulares para proyectar matrices dispersas TF-IDF a 2 o 3 ejes conservando la mayor **`Varianza explicada`** posible.
* **`UMAP 2D` (*Uniform Manifold Approximation and Projection*):** proyección no lineal que preserva vecindades locales y estructura global de densidad mejor que SVD lineal cuando los textos son cortos.
* **`Denoising AE` (*Denoising Autoencoder*):** red neuronal que aprende a reconstruir vectores limpios desde entradas perturbadas con ruido, extrayendo una representación latente compacta.

### 4.3 Hiperparámetros y Topología de Modelos
* **`Radio eps (coseno)`:** distancia coseno máxima (`1 - cos(θ)`) para considerar dos cláusulas vecinas en DBSCAN. En `0.37` separa productos específicos sin fusionarlos por conectores.
* **`min_samples`:** cantidad mínima de vecinos dentro de `eps` para formar una región densa.
* **`Core / Borde / Ruido (-1)`:**
  * **Core (Núcleo):** punto con `≥ min_samples` vecinos en `eps`.
  * **Borde (Frontera):** punto con `< min_samples` vecinos pero dentro de `eps` de un punto *Core*.
  * **Ruido (`-1`):** punto aislado fuera del radio `eps` de cualquier núcleo (consultas, notas personales, textos atípicos).
* **`Halos`:** contornos circulares/elípticos alrededor de cada agrupación de densidad para delimitar su zona en el plano 2D.
* **`Barrido k=3..6` y `Centroides C₀..Cₖ`:** prueba de k-Means con `3, 4, 5` y `6` grupos para elegir el óptimo; cada `Cᵢ` es el vector promedio del grupo.
* **`Grafo k-NN` y `Resolución γ`:** red donde cada mensaje se conecta con sus `k` vecinos más cercanos; `γ` controla el tamaño de las comunidades en Leiden (`γ` alto = más comunidades pequeñas).
* **`GMM` (*Gaussian Mixture Model*):** ajusta distribuciones gaussianas y entrega probabilidades blandas de pertenencia a cada grupo.
* **`LOF` (*Local Outlier Factor*):** compara la densidad local de un punto con la de sus vecinos para detectar anomalías (*outliers*).

### 4.4 Métricas de Evaluación
* **`Silhouette Score` / `Silhouette Coseno` (`↑`):** balance entre cohesión interna del clúster (`a`) y separación al clúster vecino más próximo (`b`), calculado como `(b - a) / max(a, b)` en `[-1, 1]`. Mayor es mejor.
* **`Davies-Bouldin` (`↓`):** promedio de la razón entre dispersión interna y distancia entre centroides. Menor es mejor (cercano a `0`).
* **`Calinski-Harabasz` (`↑`):** razón entre dispersión inter-clúster e intra-clúster ajustada por grados de libertad. Mayor es mejor.
* **`Inercia (SSE)`:** suma de distancias cuadradas de cada punto a su centroide en k-Means. Mide compacidad; disminuye al subir `k`.
* **`Modularidad Q`:** mide en Leiden cuántas aristas caen dentro de las comunidades frente a un grafo aleatorio equivalente.
* **`ARI` (`ARI vs k-Means`, `Estabilidad Bootstrap ARI`):** *Adjusted Rand Index*, mide coincidencia entre dos agrupamientos corregida por azar (`1.0` = idénticos).
* **`Coherencia NPMI`:** *Normalized Pointwise Mutual Information* sobre las palabras clave de cada comunidad; mide si los términos descriptivos realmente coocurren en el corpus.
* **`BIC` y `AIC`:** criterios de información (*Bayesian* / *Akaike*) en GMM que penalizan modelos demasiado complejos; menor valor indica mejor ajuste.
* **`Log-Odds`:** razón logarítmica de frecuencias que resalta palabras sobrerrepresentadas en un clúster frente al resto del dataset.
* **`Ablación`:** experimento comparativo que activa/desactiva módulos del pipeline para medir su impacto real en las métricas.
* **`Reducción de lectura` y `Latencia`:** ahorro porcentual de texto en la comanda sintetizada y tiempo de respuesta en milisegundos.
