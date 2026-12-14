# Guía Completa de la Interfaz Web, Código Fuente y Vocabulario Técnico

Documentación detallada de cada pestaña, subpestaña, control, gráfica, métrica y término técnico mostrado en la aplicación web **`Gestor de Pedidos · No Supervisado`**, con su ubicación exacta en el frontend, el enrutamiento HTTP y el código Python de backend.

---

## 1. Arquitectura General de Navegación y Rutas HTTP

La interfaz se sirve desde un único archivo HTML/CSS/JS en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html) mediante el servidor HTTP integrado en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py) (iniciado por [`src/main.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/main.py) en `http://127.0.0.1:8001` por defecto).

En la barra superior (`L383–L388` de [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html)) existen **4 pestañas principales**:

| Pestaña UI | Contenedor HTML | Subpestañas incluidas | Servicio / Módulo Backend Principal |
| :--- | :--- | :--- | :--- |
| **`1. DBSCAN`** | `#sec-dbscan` (`L392–L539`) | `Analizador`, `Dataset y Modelo`, `Entrenamiento` | [`src/dbscan_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/dbscan_model.py) |
| **`2. k-Means`** | `#sec-kmeans` (`L541–L669`) | `Analizador`, `Dataset y Modelo`, `Entrenamiento` | [`src/kmeans_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_service.py) + [`src/kmeans_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_model.py) |
| **`3. Leiden`** | `#sec-leiden` (`L671–L802`) | `Analizador`, `Dataset y Modelo`, `Entrenamiento` | [`src/leiden_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/leiden_service.py) + `src/vectorization/`, `src/reduction/`, `src/clustering/` |
| **`4. Comparativa`** | `#sec-comparativa` (`L804–L839`) | Vista unificada de métricas y prueba en vivo | [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py) (`/api/comparison`, `/api/compare/predict`) |

---

## 2. Pestaña `1. DBSCAN`

Implementada en `#sec-dbscan` ([`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L392-L539)). Opera a nivel de **cláusulas individuales** separando cortesía/saludos, productos pedidos y notas fuera de catálogo (ruido).

### 2.1 Subpestaña `Analizador` (`#dbscan-analizador`)
* **Qué muestra y considera:**
  * **`Mensaje del Cliente (DBSCAN)` (`#msgInput`):** caja de texto libre (`Ctrl + Enter` o botón **`Sintetizar Pedido`**).
  * **`Escenarios de prueba rápida`:** 5 chips predefinidos (`Pedido largo amable`, `Errores de tipeo (Levenshtein)`, `Pedido + Nota Ruido (-1)`, `Solo cortesía (Filtrado)`, `Consulta (Ruido)`).
  * **Ticket de salida:** cabecera **`COMANDA #000`** (`#ticketMeta`), etiqueta de intención (`#intentBadge`), comanda sintetizada (`#orderOutput`), **`Reducción de lectura`** (`#reductionInfo`) y **`Latencia`** en milisegundos (`#latencyInfo`).
  * **`Cláusulas Asignadas por DBSCAN` (`#clauseList`):** desglose frase por frase con leyenda cromática **`Verde=Pedido · Azul=Cortesía · Ámbar=Ruido (-1)`**.
  * **`Contrato JSON del Pedido` (`#jsonOutput`):** salida estructurada lista para integración con botón **`Copiar JSON`**.
  * **`Historial de Mensajes` (`#queueList`):** registro de mensajes analizados en la sesión con botón **`Vaciar`**.
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#dbscan-analizador` (`L404–L451`); `analyzeDBSCAN` (`L904`), `renderDBSCANPrediction` (`L918`) y `renderQueue` (`L939`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L404-L451).
  * **Ruta HTTP:** `POST /api/predict` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** [`src/dbscan_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/dbscan_model.py) divide el mensaje en cláusulas, corrige errores ortográficos mediante distancia de Levenshtein, vectoriza con TF-IDF, asigna cada cláusula al vecindario `eps` coseno de DBSCAN (`PEDIDO`, `CORTESIA` o `RUIDO (-1)`), extrae cantidades (`doble`, `triple`, `porción`, plurales, dígitos) y ensambla la comanda.

### 2.2 Subpestaña `Dataset y Modelo` (`#dbscan-metricas`)
* **Qué muestra y considera:**
  * **6 Tarjetas KPI (`#kpiGrid`):**
    1. `Cláusulas Corpus` (total de cláusulas, cantidad de mensajes y tamaño del vocabulario).
    2. `Clústeres DBSCAN` (cantidad total y desglose entre producto y cortesía).
    3. `Silhouette Score` (calculado con distancia coseno).
    4. `Davies-Bouldin` (*Menor es mejor*).
    5. `Ruido (-1)` (porcentaje y número de cláusulas atípicas).
    6. `Reducción Lectura` (*Ahorro en comanda*).
  * **`Agrupaciones de Puntos por Densidad (Clústeres DBSCAN + Halos)` (`#densityClusterPlot`):** proyección SVG que dibuja los puntos agrupados por densidad de clúster (`C0`, `C1`, ...) junto con sus términos TF-IDF principales y los **halos** (regiones envolventes translúcidas) de cada agrupación descubierta, más la etiqueta `Mediana ρ=... · Máx=...`.
  * **`Mapa de Topología por Densidad (Core vs. Borde vs. Ruido)` (`#scatterChart`):** proyección SVD 2D coloreada estrictamente según la topología DBSCAN de densidad (`Core`, `Borde`, `Ruido (-1)`), mostrando la **`Varianza 2D`** explicada (`#svdVarLabel`).
  * **`Composición de Puntos DBSCAN (Core / Borde / Ruido)` (`#donutChart`):** gráfico de dona que separa puntos núcleo (*core*), frontera (*borde*) y atípicos (*ruido*).
  * **`Perfil de Densidad Ordenada (Umbral min_samples)` (`#densityCurveChart`):** curva de densidad local ordenada frente al umbral de corte `min_samples`.
  * **`Curva k-Distance (Selección del radio eps)` (`#kDistChart`):** distancias al k-ésimo vecino ordenadas para detectar el punto de codo que justifica `eps`.
  * **`Sensibilidad a eps (Silhouette Score vs. % Ruido)` (`#sweepMetricsChart`):** comparación de cómo cambian el Silhouette Score y el porcentaje de ruido al variar el radio `eps`.
  * **`Top Clústeres Descubiertos sin Etiquetas` (`#clusterBarChart` y `#clustersTable`):** distribución y tabla de los clústeres principales con sus términos representativos.
  * **`Panel Matplotlib Exportado (reports/graficas_dbscan.png)` (`#matplotlibPng`):** imagen estática generada desde Python con las gráficas del entrenamiento.
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#dbscan-metricas` (`L453–L512`); `loadDBSCANStatus` (`L887`), `renderDBSCANDashboard` (`L946`), `renderDensityClusterScatter` (`L967`), `renderDensityTopologyScatter`, `renderDensityCurve`, `renderPointsDonut`, `renderKDistChart`, `renderSweepChart`, `renderClustersSummary` en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L946-L1092).
  * **Rutas HTTP:** `GET /api/status` y `GET /api/plots/png` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** cálculo de métricas, regiones de densidad, curvas `k-distance`, proyección SVD 2D y exportación a PNG dentro de [`src/dbscan_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/dbscan_model.py).

### 2.3 Subpestaña `Entrenamiento` (`#dbscan-entrenamiento`)
* **Qué muestra y considera:**
  * **Controles configurables de hiperparámetros:**
    * `Radio eps (coseno)` (`#inputEps`): valor por defecto `0.42` (rango `0.10` a `0.90`, paso `0.02`).
    * `min_samples` (`#inputMinSamples`): valor por defecto `6` (rango `2` a `25`).
    * `Vocabulario TF-IDF` (`#inputMaxFeatures`): valor por defecto `1000` (rango `200` a `3000`, paso `100`).
    * `N-gramas` (`#inputNgram`): opciones `Unigramas + Bigramas (1, 2)` o `Solo Unigramas (1, 1)`.
  * **Ejecución y monitoreo en vivo:** botón **`Entrenar DBSCAN`** (`#trainBtn`), barra de progreso (`#trainProgressBar`), **`Grafo de Entrenamiento DBSCAN (Nodos, Vecindad Coseno y Barrido de Densidad)`** (`#trainingGraph`), **`Barrido en Vivo: Silhouette Score vs. eps`** (`#liveSilhouetteChart`), **`Barrido en Vivo: Clústeres según eps`** (`#liveClustersChart`) y **`Registro de Entrenamiento en Vivo`** (`#trainLogBox`).
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#dbscan-entrenamiento` (`L514–L538`); `renderCircularGraph` (`L1093`), `startDBSCANTrain` (`L1138`) y `pollDBSCANTrain` (`L1151`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L514-L538).
  * **Rutas HTTP:** `POST /api/train/start` y `GET /api/train/status` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** el hilo de entrenamiento en [`src/dbscan_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/dbscan_model.py) reconstruye el vectorizador TF-IDF con los nuevos parámetros, ejecuta un barrido de `eps` y actualiza los artefactos en disco y en memoria.

---

## 3. Pestaña `2. k-Means`

Implementada en `#sec-kmeans` ([`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L541-L669)). Opera a nivel de **mensaje completo** usando TF-IDF y clustering por centroides.

### 3.1 Subpestaña `Analizador` (`#kmeans-analizador`)
* **Qué muestra y considera:**
  * **Entrada y selección del dataset:** botón **`Cargar ejemplo`** (`#kmDemoBtn`), selector **`Registro del dataset`** (`#kmRecordSelect`, poblado con hasta 200 registros reales), caja de texto `#kmInput` y chips rápidos de prueba.
  * **Salida de análisis:** insignia del clúster asignado (`#kmClusterBadge`), similitud coseno al centroide (`#kmSimBadge`), comanda generada (`#kmOrderOutput`), origen/fuente (`#kmSourceInfo`).
  * **`Detalles del Clúster y Ejemplos Similares`:** descripción del clúster (`#kmDetailsBox`), términos clave (`#kmTermsBox`) y ejemplos cercanos (`#kmExamplesBox`).
  * **`Ítems Extraídos` (`#kmItemsTable`):** tabla estructurada con producto, cantidad y modificadores detectados.
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#kmeans-analizador` (`L551–L599`); `analyzeKMeans` (`L1309`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L551-L599).
  * **Ruta HTTP:** `POST /api/kmeans/analyze` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** `analyze_message_unsupervised` y `DirectOrderExtractor` en [`src/kmeans_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_model.py#L394-L757) junto al adaptador [`src/kmeans_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_service.py).

### 3.2 Subpestaña `Dataset y Modelo` (`#kmeans-metricas`)
* **Qué muestra y considera:**
  * **6 Tarjetas KPI (`#kmKpiGrid`):**
    1. `Registros Cargados` (y ruta/fuente del dataset).
    2. `Nulos / Duplicados` (*Descartados al limpiar*).
    3. `Registros Válidos` (*Corpus limpio*).
    4. `Mejor k (Silueta)` (*Barrido k=3..6*).
    5. `Silhouette Score` (*Espacio TF-IDF*).
    6. `Inercia (SSE)` (*Cohesión intra-clúster*).
  * **`Proyección SVD de Mensajes y Centroides k-Means` (`#kmScatterCanvas`):** lienzo interactivo con botones **`Vista 3D`** (`#kmView3d`) y **`Vista 2D`** (`#kmView2d`). La nota `#kmVarianceNote` indica: `Varianza explicada SVD 3D: ... · Arrastra en Vista 3D para rotar · Cuadrados = Centroides`.
  * **`Evaluación de k (Silueta vs. Inercia para k=3..6)` (`#kmElbowChart`):** gráfica SVG dual (línea azul = Silhouette, línea discontinua roja = Inercia SSE).
  * **`Distribución de Mensajes por Clúster` (`#kmDistChart`):** barras horizontales por centroide `C0..Ck` con porcentaje y conteo.
  * **`Comparación Interna en Muestra (k-Means vs Jerárquico vs DBSCAN)` (`#kmInternalCompTable`):** tabla comparativa sobre muestra con columnas `Algoritmo`, `Clústeres`, `Ruido`, `Silueta`, `ARI vs k-Means` y `Nota`.
  * **`Explorador de Registros del Dataset (k-Means)` (`#kmExplorerTable`):** filtro por clúster (`#kmClusterFilter`), buscador de texto (`#kmSearchInput`) y botón limpiar filtros (`#kmClearFilters`).
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#kmeans-metricas` (`L601–L650`); `loadKMeansStatus` (`L1196`), `renderKMeansDashboard` (`L1212`), `drawKMeansScatter` (`L1261`) y `renderKMeansExplorer` (`L1293`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L1196-L1308).
  * **Ruta HTTP:** `GET /api/kmeans/status` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** `load_and_clean_dataset` (`L99–L164`), `_run_model_comparison` (`L182–L278`) y `train_unsupervised_pipeline` (`L280–L392`) en [`src/kmeans_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_model.py#L99-L392).

### 3.3 Subpestaña `Entrenamiento` (`#kmeans-entrenamiento`)
* **Qué muestra y considera:**
  * **`Control de Entrenamiento k-Means (TF-IDF + SVD 3D + Barrido k=3..6)` (`#kmTrainBtn`):** dispara el reentrenamiento completo del pipeline.
  * **`Grafo del Pipeline k-Means` (`#kmGraphStage`):** diagrama de flujo de nodos desde la carga y limpieza hasta TF-IDF, SVD 3D y evaluación de `k`.
  * **`Tabla de Evaluación por k` (`#kmEvalTable`):** muestra numéricamente para `k=3`, `k=4`, `k=5` y `k=6` su `Silhouette` e `Inercia (SSE)`.
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#kmeans-entrenamiento` (`L652–L668`) y función `renderKMeansDashboard` (`L1243`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L652-L668).
  * **Ruta HTTP:** `POST /api/kmeans/train` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** `KMeansService.start_training` y `_train_worker` en [`src/kmeans_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_service.py#L35-L61), llamando a `train_unsupervised_pipeline` en [`src/kmeans_model.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/kmeans_model.py#L280-L392).

---

## 4. Pestaña `3. Leiden`

Implementada en `#sec-leiden` ([`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L671-L802)). Modela el corpus como un **grafo k-NN** de documentos en espacio reducido con detección de comunidades (Leiden), mezcla gaussiana (GMM) y detección de anomalías (LOF).

### 4.1 Subpestaña `Analizador` (`#leiden-analizador`)
* **Qué muestra y considera:**
  * **Entrada:** selector opcional **`Ejemplo del dataset (opcional)`** (`#ldExampleSelect`) y campo `#ldInput`.
  * **`Tokens Preprocesados y Señales Estructurales` (`#ldTokensBox`, `#ldStructGrid`):** muestra los tokens normalizados resultantes del preprocesamiento y las variables estructurales extraídas del texto.
  * **Ticket y estado atípico:** comunidad Leiden asignada (`#ldClusterTitle`), etiqueta de anomalía LOF (`#ldOutlierBadge`), texto de síntesis (`#ldSummaryText`), nota de comunidad (`#ldLeidenNote`) y puntuación LOF (`#ldLofInfo`).
  * **`Comanda Estructurada · Ítems Extraídos` (`#ldItemsTable`, `#ldContractBox`):** tabla de ítems de la comanda y contrato JSON estructurado.
  * **`Probabilidades GMM por Clúster` (`#ldGmmProbsBox`):** distribución probabilística blanda (*soft clustering*) de pertenencia del mensaje a cada componente gaussiano.
  * **`Palabras Clave (Log-Odds) y Vecinos Similares` (`#ldKeywordsBox`, `#ldSimilarBox`):** términos más característicos del clúster calculados con Log-Odds y los documentos más cercanos en el espacio vectorial.
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#leiden-analizador` (`L683–L737`); `analyzeLeiden` (`L1459`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L683-L737).
  * **Rutas HTTP:** `POST /api/leiden/analyze` y `GET /api/leiden/examples` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** [`src/leiden_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/leiden_service.py) y módulos de extracción estructural en [`src/vectorization/structural_features.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/structural_features.py).

### 4.2 Subpestaña `Dataset y Modelo` (`#leiden-metricas`)
* **Qué muestra y considera:**
  * **6 Tarjetas KPI (`#ldKpiGrid`):**
    1. `Corpus sin Etiquetas` (*Documentos procesados*).
    2. `Comunidades Leiden` (número de comunidades y `Resolución γ`).
    3. `Silhouette Coseno` (*Balance intra/inter*).
    4. `Davies-Bouldin` (*Menor es mejor*).
    5. `Atípicos LOF` (`%` y *Tolerancia a outliers*).
    6. `Modularidad / ARI` (*Grafo k-NN / Bootstrap*).
  * **`Proyección UMAP 2D · Comunidades Leiden` (`#ldUmapCanvas`):** mapa bidimensional UMAP donde cada punto es un documento coloreado por su comunidad Leiden.
  * **`Composición LOF (Normal vs. Atípico)` (`#ldLofDonut`):** dona con proporción de pedidos normales (*inliers*) vs. atípicos (*outliers*).
  * **`Barrido de Resolución Leiden (γ vs Modularidad y Silhouette)` (`#ldSweepChart`):** línea verde para `Silhouette` y línea azul punteada para `Modularidad`.
  * **`Barrido GMM Complementario (k vs Silhouette Coseno)` (`#ldGmmChart`):** curva violeta del comportamiento de GMM al variar `k`.
  * **Tres gráficos de ablación:**
    * `Ablación: Silhouette Coseno por Configuración` (`#ldAbSilChart`)
    * `Ablación: Estabilidad Bootstrap ARI` (`#ldAbAriChart`)
    * `Ablación: Coherencia NPMI por Configuración` (`#ldAbNpmiChart`)
  * **`Tabla Completa de Ablación (reports/ablation_table.csv)` (`#ldAblationTable`):** columnas `Configuración`, `Método`, `Clústeres`, `Silhouette`, `Modularidad`, `ARI Bootstrap`, `NPMI` y `BIC`.
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#leiden-metricas` (`L739–L777`); `loadLeidenAll` (`L1342`), `renderLeidenDashboard` (`L1359`), `drawLeidenUmap` (`L1407`), `renderLeidenLofDonut` (`L1426`) y `renderLeidenAblationBars` (`L1444`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L1342-L1458).
  * **Rutas HTTP:** `GET /api/leiden/status` y `GET /api/leiden/metrics` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** [`src/leiden_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/leiden_service.py), vectorización en [`src/vectorization/ppmi_svd.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/ppmi_svd.py) y [`src/vectorization/fasttext_scratch.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/fasttext_scratch.py), reducción en [`src/reduction/umap_reducer.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/reduction/umap_reducer.py) y [`src/reduction/denoising_ae.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/reduction/denoising_ae.py), y clustering en [`src/clustering/leiden_knn.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/leiden_knn.py), [`src/clustering/gmm_clusterer.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/gmm_clusterer.py) y [`src/clustering/lof_outliers.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/lof_outliers.py).

### 4.3 Subpestaña `Entrenamiento` (`#leiden-entrenamiento`)
* **Qué muestra y considera:**
  * **`Reentrenamiento del Pipeline Completo Leiden`:** descripción visible en pantalla: *"Ejecuta Fases 1–6: Limpieza → PPMI/FastText → UMAP + Denoising AE → Grafo k-NN Leiden + GMM + LOF → Evaluación"*.
  * Botón de inicio (`#ldTrainBtn`), lista de 6 fases (`#ldPhaseList`) y barra de progreso (`#ldTrainBar`).
  * **`Grafo del Pipeline Leiden (Nodos y Retroalimentación de Parámetros)` (`#ldGraphStage`):** grafo del flujo completo y retroalimentación de hiperparámetros.
  * **`Barrido Leiden en Vivo (Modularidad y N.º de Clústeres)` (`#ldLiveLeidenChart`):** evolución del barrido sobre `γ`.
  * **`Barrido GMM en Vivo (BIC y AIC)` (`#ldLiveGmmChart`):** evolución de los criterios de información para selección de `k` en GMM.
  * **`Logs en Vivo (Leiden)` (`#ldLogBox`):** salida en tiempo real del proceso en segundo plano.
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#leiden-entrenamiento` (`L779–L801`); `pollLeidenTrain` (`L1507`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L779-L801).
  * **Rutas HTTP:** `POST /api/leiden/train/start` y `GET /api/leiden/train/status` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).
  * **Backend Python:** [`src/leiden_service.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/leiden_service.py) orquesta las 6 fases llamando a PPMI/FastText, UMAP/Denoising AE, Leiden k-NN, GMM y LOF.

---

## 5. Pestaña `4. Comparativa`

Implementada en `#sec-comparativa` ([`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L804-L839)). No tiene subpestañas: concentra la comparación directa de los 3 modelos en una sola vista.

* **Qué muestra y considera:**
  * Botón **`Actualizar Comparativa`** (`#refreshCompBtn`).
  * **KPIs ganadores (`#compWinnerKpis`):** destaca qué modelo lidera en `Silhouette ↑` (mayor es mejor), `Davies-Bouldin ↓` (menor es mejor), `Calinski-Harabasz ↑` (mayor es mejor) y total de `Modelos Integrados`.
  * **4 Gráficas de barras comparativas:**
    * `#compSilChart`: Silhouette Score por modelo.
    * `#compDbChart`: Índice Davies-Bouldin por modelo.
    * `#compClustersChart`: Cantidad de clústeres/comunidades descubiertos.
    * `#compNoiseChart`: Porcentaje de ruido / atípicos detectados.
  * **`Tabla Comparativa Consolidada` (`#compTable`):** resumen lado a lado de DBSCAN, k-Means y Leiden.
  * **`Prueba Comparativa en Vivo (Mismo Mensaje en los 3 Modelos)` (`#compMsgInput`, `#compRunBtn`, `#compLiveResults`):** envía simultáneamente un mismo texto de pedido a los 3 pipelines para contrastar las comandas, clústeres y salidas obtenidas.
* **Dónde está en el código y cómo se aplica:**
  * **HTML / JS:** `#sec-comparativa` (`L804–L839`); `renderCompareBars` (`L1533`), `loadComparison` (`L1542`) y `runLiveComparison` (`L1564`) en [`src/ui/index.html`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/ui/index.html#L804-L839).
  * **Rutas HTTP:** `GET /api/comparison` y `POST /api/compare/predict` en [`src/web_ui.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/web_ui.py).

---

## 6. Vocabulario Técnico Completo (Parámetros, Términos y Textos de la UI)

### 6.1 Representación de Texto (NLP y Vectorización)
* **`Vocabulario TF-IDF` (`#inputMaxFeatures`):** número máximo de términos únicos (palabras o pares de palabras) que conserva el vectorizador `TfidfVectorizer`. Cada documento o cláusula se convierte en un vector numérico con esa dimensión máxima. En DBSCAN permite ajustar entre `200` y `3000` (por defecto `1000`).
* **`TF-IDF` (*Term Frequency – Inverse Document Frequency*):** ponderación numérica que da más peso a palabras frecuentes dentro de un mensaje concreto pero poco comunes en todo el corpus (por ejemplo, `"cheeseburger"` o `"papitas"` pesan mucho más que `"de"` o `"por"`).
* **`N-gramas`:** secuencias contiguas de `n` palabras extraídas del texto.
  * **`Solo Unigramas (1, 1)`:** considera únicamente palabras sueltas (`"hamburguesa"`, `"doble"`, `"cebolla"`).
  * **`Unigramas + Bigramas (1, 2)`:** considera palabras sueltas **y** pares consecutivos (`"sin cebolla"`, `"hamburguesa doble"`, `"por favor"`), lo que mejora la separación semántica en pedidos.
* **`Distancia de Levenshtein`:** métrica de distancia de edición que mide el número mínimo de inserciones, eliminaciones o sustituciones de caracteres para transformar una palabra mal escrita en su término real del menú (por ejemplo, corregir `"hamburgesa"` o `"sebolla"` en DBSCAN).
* **`Tokens Preprocesados` (en Leiden):** lista de unidades léxicas limpias (en minúsculas, sin signos innecesarios y normalizadas) que entran a los modelos de vectorización.
* **`Señales Estructurales` (en Leiden):** atributos explícitos calculados fuera de la bolsa de palabras (por ejemplo longitud del mensaje, conteo numérico, presencia de signos o patrones de pedido) en [`src/vectorization/structural_features.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/structural_features.py).
* **`PPMI + SVD`:** matriz de **Positive Pointwise Mutual Information** (mide cuántas veces aparecen juntas dos palabras más allá del azar, descartando valores negativos) comprimida luego mediante **SVD** para obtener vectores densos de palabras/documentos en [`src/vectorization/ppmi_svd.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/ppmi_svd.py).
* **`FastText`:** algoritmo de embeddings que representa palabras a partir de sus subpalabras (*subwords* o n-gramas de caracteres), permitiendo generar vectores incluso para errores tipográficos o variantes morfológicas (`"papitas"`, `"papas"`) en [`src/vectorization/fasttext_scratch.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/vectorization/fasttext_scratch.py).

### 6.2 Reducción Dimensional y Visualización
* **`SVD 2D` / `SVD 3D` (*Truncated Singular Value Decomposition*):** técnica lineal que proyecta matrices dispersas TF-IDF de alta dimensión hacia 2 ejes (para los gráficos planos de DBSCAN) o 3 ejes (para **`Vista 3D`** y **`Vista 2D`** de k-Means).
* **`Varianza explicada` (`Varianza 2D` / `Varianza explicada SVD 3D`):** porcentaje de la información estadística original del texto que logra retener la proyección reducida en 2 o 3 dimensiones.
* **`UMAP 2D` (*Uniform Manifold Approximation and Projection*):** técnica no lineal de reducción dimensional usada en Leiden ([`src/reduction/umap_reducer.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/reduction/umap_reducer.py)) que preserva tanto la vecindad local entre pedidos similares como la estructura global entre comunidades.
* **`Denoising AE` (*Denoising Autoencoder*):** red neuronal autoencoder entrenada en [`src/reduction/denoising_ae.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/reduction/denoising_ae.py) para reconstruir los vectores limpios a partir de entradas con ruido artificial, obteniendo un espacio latente compacto y robusto antes de construir el grafo de clustering.

### 6.3 Hiperparámetros y Conceptos de Clustering
* **`Radio eps (coseno)` (`#inputEps`):** distancia máxima permitida entre dos vectores (usando distancia coseno: `1 - similitud_coseno`) para considerarlos vecinos en DBSCAN. Si `eps` es muy pequeño, casi todo queda como ruido; si es muy grande, clústeres distintos se fusionan.
* **`min_samples` (`#inputMinSamples`):** número mínimo de puntos vecinos dentro del radio `eps` necesarios para que una cláusula forme una región densa (punto núcleo). Define **`Perfil de Densidad Ordenada (Umbral min_samples)`**.
* **`Core / Borde / Ruido (-1)`:** clasificación topológica de cada punto en DBSCAN:
  * **Core (núcleo):** punto con al menos `min_samples` vecinos dentro de `eps`.
  * **Borde (frontera):** punto con menos de `min_samples` vecinos, pero ubicado dentro del radio `eps` de un punto *Core*.
  * **Ruido (`-1`):** punto aislado que no alcanza la densidad mínima ni toca ningún punto *Core* (por ejemplo, mensajes atípicos como `"cumpleaños de mi mamá"` o consultas de pago).
* **`Halos` (en `Clústeres DBSCAN + Halos`):** regiones envolventes semitransparentes alrededor de cada agrupación densa en el gráfico SVG para distinguir visualmente el área de densidad de cada clúster frente a los puntos dispersos de ruido.
* **`Curva k-Distance`:** gráfica de las distancias de cada punto a su `k`-ésimo vecino más cercano, ordenadas de menor a mayor. El punto donde la curva sube bruscamente ("codo") sugiere el valor óptimo de **`Radio eps`**.
* **`TF-IDF + SVD 3D + Barrido k=3..6` (en k-Means):** resume los 3 pasos centrales del entrenamiento de k-Means: (1) vectorizar el corpus limpio con `TF-IDF`, (2) proyectarlo a 3 coordenadas con `SVD 3D` para visualización interactiva, y (3) entrenar múltiples modelos probando `k = 3, 4, 5, 6` clústeres para elegir automáticamente el mejor según Silhouette.
* **`Centroides C₀..Cₖ`:** vector promedio central de cada clúster en k-Means (dibujados como **cuadrados** en el gráfico 3D/2D). Todo mensaje nuevo se asigna al centroide con menor distancia / mayor similitud coseno.
* **`Grafo k-NN` (*k-Nearest Neighbors Graph*):** red donde cada mensaje es un nodo y se conecta con aristas hacia sus `k` mensajes más parecidos. Es la estructura base sobre la que opera el algoritmo **Leiden**.
* **`Resolución γ` (gamma, en Leiden):** hiperparámetro de granularidad del algoritmo Leiden ([`src/clustering/leiden_knn.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/leiden_knn.py)). Valores bajos de `γ` producen pocas comunidades grandes; valores altos dividen el grafo en muchas comunidades más pequeñas y específicas.
* **`GMM` (*Gaussian Mixture Model*):** modelo probabilístico complementario ([`src/clustering/gmm_clusterer.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/gmm_clusterer.py)) que ajusta `k` distribuciones gaussianas y calcula probabilidades suaves (**`Probabilidades GMM por Clúster`**) de pertenencia a cada grupo.
* **`LOF` (*Local Outlier Factor*):** detector no supervisado de anomalías ([`src/clustering/lof_outliers.py`](file:///c:/Users/cabam/OneDrive/Escritorio/Proyectos/Machine%20no%20supervisado/src/clustering/lof_outliers.py)) que compara la densidad local de un mensaje contra la de sus vecinos para marcar pedidos normales (*inliers*) o atípicos (*outliers*).

### 6.4 Métricas de Evaluación y Diagnóstico
* **`Silhouette Score` / `Silhouette Coseno`:** mide simultáneamente qué tan cerca está cada punto de su propio clúster (cohesión) y qué tan lejos está del clúster vecino más cercano (separación). Va de `-1` a `+1` (**mayor es mejor**, indicado como `Silhouette ↑`).
* **`Davies-Bouldin`:** razón promedio entre la dispersión interna de cada clúster y la distancia entre clústeres distintos. **Menor es mejor** (`Davies-Bouldin ↓`), con óptimo teórico cercano a `0`.
* **`Calinski-Harabasz`:** cociente entre la varianza entre clústeres y la varianza dentro de los clústeres. **Mayor es mejor** (`Calinski-Harabasz ↑`), indicando grupos compactos y bien separados.
* **`Inercia (SSE)` (*Sum of Squared Errors*):** suma de las distancias al cuadrado de cada mensaje respecto al centroide de su clúster en k-Means. Mide cohesión intra-clúster; siempre disminuye al aumentar `k`, por lo que se observa en conjunto con Silhouette en la gráfica de codo (`k=3..6`).
* **`Modularidad Q` (en Leiden):** métrica propia de grafos que evalúa la densidad de enlaces dentro de las comunidades frente a los enlaces que cruzan entre comunidades distintas. Valores más altos reflejan comunidades mejor aisladas en el grafo k-NN.
* **`ARI vs k-Means` y `Estabilidad Bootstrap ARI` (*Adjusted Rand Index*):** mide el grado de concordancia entre dos particiones del mismo conjunto de datos (por ejemplo entre k-Means y DBSCAN, o entre múltiples remuestreos *bootstrap* del pipeline Leiden en el estudio de ablación), corregido por azar (`1.0` = coincidencia perfecta, `0.0` = asignación aleatoria).
* **`Coherencia NPMI` (*Normalized Pointwise Mutual Information*):** mide la coherencia semántica de las palabras principales extraídas de cada comunidad; valores positivos altos indican que los términos clave de un clúster realmente coexisten en pedidos reales.
* **`BIC` (*Bayesian Information Criterion*) y `AIC` (*Akaike Information Criterion*):** criterios estadísticos usados durante el **`Barrido GMM`** para equilibrar la verosimilitud del ajuste frente a la complejidad (número de parámetros / componentes `k`); valores menores señalan mejor equilibrio.
* **`Log-Odds` (en `Palabras Clave (Log-Odds)`):** razón logarítmica de probabilidades que identifica qué palabras ocurren con mucha mayor frecuencia relativa dentro de un clúster específico en comparación con el resto del corpus.
* **`Ablación` (`Tabla Completa de Ablación`):** experimento sistemático en Leiden donde se prueban distintas combinaciones de vectorización/reducción (por ejemplo `PPMI+Estruct`, con o sin stopwords, con o sin Denoising AE) para medir el aporte real de cada componente sobre `Silhouette`, `Modularidad`, `ARI Bootstrap`, `NPMI` y `BIC`.
* **`Reducción de lectura` y `Latencia`:** métricas operativas del analizador que cuantifican respectivamente cuánto texto de cortesía/relleno se ahorró al leer la comanda sintetizada frente al mensaje original (`%`) y el tiempo de inferencia del modelo (`ms`).
