# Documentación Completa del Proyecto Integrado · Aprendizaje No Supervisado (NLP)

Sistema en Python para analizar y sintetizar pedidos de restaurante escritos en lenguaje natural usando **3 modelos de Machine Learning No Supervisado** (**DBSCAN**, **k-Means** y **Leiden**) integrados bajo una misma interfaz web con una 4.ª pestaña **Comparativa**.

---

## 1. Los 3 Modelos Integrados

Ninguno de los 3 modelos utiliza etiquetas de clase (`intencion` ni `bio_tags`) durante el entrenamiento; todos aprenden patrones directamente del texto sin supervisar.

### 1.1 Modelo 1: DBSCAN (`romane-camilo`) — Clustering por Densidad en Cláusulas
- **Idea central:** Divide cada mensaje largo en **cláusulas cortas** (separando saludos, muletillas de cortesía e ítems de comida), las vectoriza con **TF-IDF (unigramas y bigramas)** y aplica **DBSCAN** con **distancia coseno**.
- **Cómo clasifica puntos:**
  - **Core (Núcleo):** Cláusula con al menos `min_samples` vecinos dentro del radio $\varepsilon$ (`eps`). Forma los patrones densos de saludos típicos y productos frecuentes.
  - **Borde:** Cláusula alcanzable desde un punto Core, pero con menos de `min_samples` vecinos propios.
  - **Ruido (`-1`):** Frases únicas, consultas o notas atípicas que DBSCAN aísla automáticamente sin contaminar los clústeres.
- **Síntesis:** Perfila cada clúster contra el catálogo (`data/menu_ontology.json`) usando coincidencia exacta + **Distancia de Levenshtein** (tolerancia a errores ortográficos como *hamburgesa*, *cervesa*, *sebolla*), descarta la cortesía y genera la comanda rápida + contrato JSON.

### 1.2 Modelo 2: k-Means (`ricardo-alex`) — Clustering por Particiones en Mensajes
- **Idea central:** Limpia y deduplica los mensajes completos del dataset, construye una matriz **TF-IDF**, reduce dimensionalidad a **3D con TruncatedSVD** para visualización y ejecuta **k-Means** evaluando $k \in \{3, 4, 5, 6\}$.
- **Selección automática:** Elige el mejor $k$ maximizando el **Silhouette Score** y minimizando la inercia (SSE).
- **Síntesis:** Asigna cada mensaje nuevo al centroide más cercano (midiendo similitud coseno), muestra los términos clave del clúster + ejemplos históricos similares y extrae la comanda estructurada mediante `DirectOrderExtractor`.

### 1.3 Modelo 3: Leiden (`jhoan-franklin`) — Comunidades en Grafo $k$-NN + UMAP + GMM + LOF
- **Idea central:** Pipeline no supervisado de 6 fases que combina múltiples representaciones vectoriales:
  1. **Limpieza y tokenización** (con y sin *stopwords*).
  2. **Vectorización híbrida:** **PPMI + SVD** (co-ocurrencia semántica), **FastText** entrenado desde cero y **características estructurales** (conteo de productos, negaciones, signos, longitud).
  3. **Reducción no lineal:** **UMAP** y un **Denoising Autoencoder (DAE)** en PyTorch.
  4. **Clustering principal (Leiden):** Construye un grafo de vecinos más cercanos ($k$-NN) y maximiza la **modularidad $Q$** variando la resolución $\gamma \in [0.2, 1.2]$.
  5. **Modelos complementarios:** **GMM** (*Gaussian Mixture Model*) para asignación probabilística suave y **LOF** (*Local Outlier Factor*) para detección de mensajes atípicos.
  6. **Evaluación y Ablación:** Compara 8+ configuraciones distintas de representaciones y algoritmos.

---

## 2. En Qué Parte del Código Está Cada Modelo

| Modelo / Módulo | Archivos principales | Responsabilidad exacta |
| :--- | :--- | :--- |
| **DBSCAN** (`romane-camilo`) | `src/dbscan_model.py`<br>`src/train_dbscan.py`<br>`src/web_ui.py` (`DBSCANService`) | Segmentación de cláusulas, `TfidfVectorizer`, `DBSCAN(metric="cosine")`, densidad local $\rho$, Levenshtein, SVD 2D, gráficas PNG y entrenamiento CLI/en vivo. |
| **k-Means** (`ricardo-alex`) | `src/kmeans_model.py`<br>`src/kmeans_service.py` | Carga/limpieza del dataset, `train_unsupervised_pipeline`, barrido $k=3..6$, SVD 3D, `DirectOrderExtractor` y adaptador web (`KMeansService`). |
| **Leiden** (`jhoan-franklin`) | `src/leiden_service.py`<br>`src/data_prep.py`, `src/eda.py`<br>`src/preprocessing/text_cleaner.py`<br>`src/vectorization/*`<br>`src/reduction/*`<br>`src/clustering/*`<br>`src/evaluation/*` | Preprocesamiento, `PPMISVDVectorizer`, `FastText`, rasgos estructurales, `UMAP`, `DenoisingAutoencoder`, `Leiden k-NN`, `GMM`, `LOF`, ablación y servicio web (`LeidenService`). |
| **Servidor Web y Comparativa** | `src/web_ui.py`<br>`src/main.py` | Servidor HTTP en Python puro (`ThreadingHTTPServer`), endpoints `/api/status`, `/api/predict`, `/api/kmeans/*`, `/api/leiden/*`, **`/api/comparison`** y **`/api/compare/predict`**. |
| **Interfaz Web (4 Pestañas)** | `src/ui/index.html` | Interfaz unificada: pestañas **1. DBSCAN**, **2. k-Means**, **3. Leiden** (cada una con *Analizador*, *Dataset y Modelo* y *Entrenamiento*) y **4. Comparativa**. |

---

## 3. Estructura de Carpetas del Proyecto

```text
Machine no supervisado/
├── data/
│   ├── menu_ontology.json          # Catálogo de productos, sinónimos, modificadores y cantidades
│   ├── raw/
│   │   └── menu_ontology.json      # Copia utilizada por el pipeline Leiden
│   ├── dataset/
│   │   ├── train.json              # 1,849 mensajes de entrenamiento (se usa solo el texto)
│   │   ├── val.json                # 387 mensajes de validación (se usa solo el texto)
│   │   ├── test.json               # 389 mensajes de prueba
│   │   └── dataset_pedidos_lote1.csv
│   └── processed/                  # Matrices intermedias (.npz) del pipeline Leiden
├── models/
│   ├── dbscan_modelo.joblib        # Modelo DBSCAN serializado
│   ├── dbscan_metrics.json         # Métricas y densidad local de DBSCAN
│   ├── inference_bundle.joblib     # Bundle UMAP + GMM + LOF + corpus para Leiden
│   ├── ppmi_svd_nostop.npz         # Vectores PPMI+SVD
│   ├── fasttext_nostop.pt          # Pesos FastText (PyTorch)
│   ├── denoising_ae.pt             # Pesos Denoising Autoencoder (PyTorch)
│   └── vocab_*.json                # Vocabularios guardados
├── reports/
│   ├── graficas_dbscan.png         # Panel 2×3 de Matplotlib (incluye densidad DBSCAN)
│   ├── phase4_5_summary.json       # Barridos de Leiden, GMM, UMAP y DAE
│   ├── phase6_evaluation.json      # Perfiles de clústeres y resultados de ablación
│   ├── ablation_table.csv          # Tabla comparativa de ablación
│   ├── eda_summary.json            # Estadísticas exploratorias del corpus
│   └── figures/                    # Figuras generadas por EDA y evaluación Leiden
├── src/
│   ├── main.py                     # Punto de entrada principal (abre http://127.0.0.1:8000)
│   ├── web_ui.py                   # Servidor HTTP y API REST de los 3 modelos + comparativa
│   ├── dbscan_model.py             # Núcleo DBSCAN + Levenshtein + densidad + Matplotlib
│   ├── train_dbscan.py             # Entrenamiento CLI de DBSCAN
│   ├── kmeans_model.py             # Núcleo k-Means + SVD 3D + extractor de comandas
│   ├── kmeans_service.py           # Adaptador web de k-Means
│   ├── leiden_service.py           # Adaptador web + inferencia segura de Leiden
│   ├── clustering/                 # leiden_knn.py, gmm_clusterer.py, lof_outliers.py
│   ├── vectorization/              # ppmi_svd.py, fasttext_scratch.py, structural_features.py
│   ├── reduction/                  # umap_reducer.py, denoising_ae.py
│   ├── preprocessing/              # text_cleaner.py
│   ├── evaluation/                 # metrics.py, run_evaluation.py
│   └── ui/
│       └── index.html              # Interfaz web unificada de 4 pestañas
├── requirements.txt                # Lista de dependencias Python
├── README.md                       # Guía rápida e instalación
├── DOCUMENTACION_PROYECTO_INTEGRADO.md
├── EXPLICACION_MODELO_DBSCAN.md
└── BIBLIOGRAFIA_DBSCAN.md
```

---

## 4. Dependencias Utilizadas (`requirements.txt`) y Para Qué Sirven

| Dependencia | Para qué se usa en el proyecto |
| :--- | :--- |
| `numpy` | Operaciones matriciales y vectoriales en los 3 modelos (embeddings, pesos, distancias, proyecciones). |
| `scipy` | Manejo eficiente de matrices dispersas (*sparse*) producidas por `TfidfVectorizer` y `PPMI`. |
| `pandas` | Lectura, limpieza, deduplicación y tabulación de los datasets CSV/JSON (especialmente en k-Means y EDA). |
| `scikit-learn` | Algoritmos `DBSCAN`, `KMeans`, `GaussianMixture`, `LocalOutlierFactor`, `TfidfVectorizer`, `TruncatedSVD`, `NearestNeighbors`, `cosine_similarity` y métricas (`silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score`). |
| `umap-learn` | Reducción de dimensionalidad no lineal **UMAP** para proyectar vectores de alta dimensión preservando estructura local en Leiden. |
| `igraph` | Construcción y manipulación eficiente del grafo de vecinos más cercanos ($k$-NN) en el pipeline Leiden. |
| `leidenalg` | Algoritmo de detección de comunidades **Leiden** sobre el grafo `igraph` maximizando la modularidad $Q$. |
| `torch` | Implementación en **PyTorch** del modelo **FastText** desde cero y del **Denoising Autoencoder (DAE)** en el pipeline Leiden. |
| `joblib` | Serialización y carga rápida de modelos entrenados (`dbscan_modelo.joblib`, `inference_bundle.joblib`). |
| `matplotlib` | Generación y exportación de gráficas estáticas de evaluación (`reports/graficas_dbscan.png` y `reports/figures/*.png`). |
| `seaborn` | Estilizado estadístico de figuras en los scripts de EDA y evaluación. |
| `tqdm` | Barras de progreso durante el entrenamiento por consola de las fases del pipeline Leiden. |

*(Nota: El servidor web usa `http.server.ThreadingHTTPServer` de la librería estándar de Python, por lo que no requiere Flask, Django ni FastAPI).*

---

## 5. Las Métricas y Qué Representan

En aprendizaje no supervisado no existe *accuracy* ni matriz de confusión de entrenamiento; se evalúa la **calidad geométrica y estructural** de los clústeres:

| Métrica | Rango / Criterio | Qué mide |
| :--- | :--- | :--- |
| **Silhouette Score** | `[-1, 1]` (**↑ mayor es mejor**) | Balance entre cohesión intra-clúster (qué tan cerca está un punto de su grupo) y separación inter-clúster (qué tan lejos está del grupo vecino más cercano). |
| **Davies-Bouldin Index (DB)** | `[0, ∞)` (**↓ menor es mejor**) | Promedio de la similitud máxima entre cada clúster y el más cercano a él (dispersión interna dividida por distancia entre centroides). Menor solapamiento = valor más bajo. |
| **Calinski-Harabasz Index (CH)** | `[0, ∞)` (**↑ mayor es mejor**) | Razón entre la dispersión *entre* clústeres y la dispersión *dentro* de los clústeres. Premia grupos compactos y bien separados. |
| **Inercia (SSE)** *(k-Means)* | `[0, ∞)` (**↓ menor es mejor**) | Suma de las distancias cuadráticas de cada mensaje al centroide de su clúster. Se usa para el Método del Codo. |
| **Modularidad ($Q$)** *(Leiden)* | `[-0.5, 1]` (**↑ mayor es mejor**) | Mide qué tan densas son las conexiones dentro de cada comunidad del grafo $k$-NN en comparación con un grafo aleatorio. Valores $> 0.9$ indican comunidades muy marcadas. |
| **Ruido / Outliers (%)** | `[0%, 100%]` | Porcentaje de puntos atípicos aislados: en DBSCAN son puntos `-1` (fuera de regiones densas), en Leiden son los detectados por **LOF**, y en k-Means es `0%` porque fuerza todos los puntos a un centroide. |
| **Densidad Local ($\rho_i$)** *(DBSCAN)* | Entero $\ge 0$ | Número de cláusulas vecinas dentro del radio coseno $\varepsilon$ alrededor del punto $i$. Si $\rho_i \ge \text{min\_samples}$, el punto es **Core**. |
| **LOF Score** *(Leiden)* | `> 0` | *Local Outlier Factor*: compara la densidad local de un mensaje con la de sus vecinos. Valores altos indican un mensaje atípico. |
| **DAE MSE** *(Leiden)* | `≥ 0` (**↓ menor es mejor**) | Error cuadrático medio de reconstrucción del *Denoising Autoencoder* (mide qué tan bien comprime y reconstruye el vector original). |
| **Reducción de Lectura (%)** *(DBSCAN)* | `[0%, 100%]` (**↑ mayor es mejor**) | Métrica de negocio: porcentaje de caracteres eliminados entre el mensaje original del cliente y la comanda sintetizada final. |

---

## 6. Las Gráficas y Qué Representan las Comparativas

### 6.1 Gráficas en DBSCAN (`1. DBSCAN → Dataset y Modelo`)
1. **Gráfica de Densidad Local DBSCAN (Histograma):** Muestra cuántas cláusulas caen en cada rango de densidad $\rho$ (vecinos dentro de `eps`). Separa visualmente en **Rojo** los puntos aislados/ruido ($\rho=1$), en **Ámbar** los de baja densidad ($< \text{min\_samples}$) y en **Verde** los puntos núcleo densos ($\ge \text{min\_samples}$).
2. **Perfil de Densidad Ordenada:** Curva en escala logarítmica con todas las cláusulas ordenadas por densidad local y una línea horizontal roja en `min_samples`; todo lo que queda por encima forma regiones Core.
3. **Proyección 2D (TruncatedSVD):** Mapa espacial de las cláusulas agrupadas (Verde = Producto, Azul = Cortesía/Relleno, Rojo = Ruido `-1`).
4. **Donut Core / Borde / Ruido:** Proporción exacta de puntos núcleo, frontera y ruido en el corpus.
5. **Curva k-Distance:** Distancia coseno al `min_samples`-ésimo vecino ordenada ascendentemente; el "codo" justifica el valor elegido de `eps`.
6. **Sensibilidad a `eps`:** Muestra simultáneamente cómo varía el **Silhouette Score** y el **% de Ruido** al cambiar el radio `eps`.
7. **Panel Matplotlib (`reports/graficas_dbscan.png`):** Exportación 2×3 descargable con todas las gráficas anteriores.

### 6.2 Gráficas en k-Means (`2. k-Means → Dataset y Modelo`)
- **Evaluación por $k$ ($k=3..6$):** Curva de Silhouette e Inercia para justificar el $k$ óptimo.
- **Distribución de Clústeres y Scatter 2D (SVD):** Tamaño de cada partición y dispersión de los mensajes.

### 6.3 Gráficas en Leiden (`3. Leiden → Dataset y Modelo`)
- **Barrido de Resolución ($\gamma$):** Evolución de **Silhouette** y **Modularidad $Q$** según la granularidad $\gamma$ del algoritmo Leiden.
- **Barrido GMM ($k$)** y **Tabla de Ablación:** Compara el impacto real de combinar PPMI, FastText, rasgos estructurales, UMAP y *stopwords*.

### 6.4 Qué representa la Pestaña `4. Comparativa`
Consolida en un mismo plano las métricas reales obtenidas por los 3 modelos sobre el dataset del restaurante:

| Modelo | Enfoque | Clústeres | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-H (↑) | Ruido / Outliers |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DBSCAN** | Densidad sobre cláusulas | 123 | `0.6658` | `3.2823` | `2826.2` | `17.18%` |
| **k-Means** | Particiones sobre mensajes | 5 | `0.0383` | `1.0788` | `21.74` | `0.0%` |
| **Leiden** | Grafos $k$-NN + UMAP | 38 | `0.7902` | `0.5266` | `32901.02` | `5.0%` |

- **Interpretación comparativa:**
  - **Leiden** logra la mejor separación geométrica global (*Silhouette* `0.7902`, *Davies-Bouldin* `0.5266`, *Calinski-Harabasz* `32901.02`) gracias a la representación híbrida `PPMI + Estructurales + UMAP`.
  - **DBSCAN** logra un excelente *Silhouette* (`0.6658`) trabajando directamente a nivel de **cláusulas** (sin requerir UMAP ni PyTorch), aislando `17.18%` de frases atípicas como ruido y reduciendo en promedio `61.11%` el texto a leer en cocina.
  - **k-Means** sirve como línea base clásica por particiones: al operar en TF-IDF puro sobre mensajes completos sin aislar ruido (`0%`), obtiene menor separación (*Silhouette* `0.0383`), demostrando por qué los métodos de densidad (DBSCAN) y grafos (Leiden) superan a k-Means en texto coloquial.
- **Comparador en vivo:** Permite ingresar un mismo mensaje y ver simultáneamente la salida de los 3 modelos en tiempo real.

---

## 7. Glosario de Símbolos y Siglas

| Símbolo / Sigla | Nombre completo | Significado en el proyecto |
| :--- | :--- | :--- |
| **$\varepsilon$ (`eps`)** | Radio de vecindad (Épsilon) | Distancia máxima coseno para que dos cláusulas se consideren vecinas en DBSCAN (`0.42`). |
| **$\rho$ (`rho`)** | Densidad local | Número de vecinos de un punto dentro del radio $\varepsilon$ (`density_stats`). |
| **`min_samples`** | Vecinos mínimos | Umbral mínimo de densidad $\rho$ para declarar un punto como **Core** en DBSCAN (`6`). |
| **`-1`** | Etiqueta de Ruido / Outlier | Etiqueta asignada por DBSCAN y LOF a los puntos atípicos que no pertenecen a ningún clúster. |
| **$k$** | Número de clústeres o vecinos | En k-Means: cantidad de centroides ($k=3..6$). En k-Distance y Leiden: número de vecinos más cercanos ($k$-NN). |
| **$\mu_j$** | Centroide del clúster $j$ | Vector promedio que representa el centro geométrico de un grupo en k-Means. |
| **$\gamma$ (Gamma)** | Parámetro de resolución | Controla la granularidad de las comunidades en Leiden: mayor $\gamma$ genera más comunidades pequeñas. |
| **$Q$** | Modularidad | Calidad de la partición en comunidades de un grafo en Leiden (cercano a `1.0` = comunidades muy definidas). |
| **$\beta$ (Beta) / $F_\beta$** | Peso de Recall vs. Precision | En evaluación supervisada de referencia (*Machine Proyecto 2*): $F_\beta = \frac{(1+\beta^2)PR}{\beta^2 P + R}$. Con $\beta=1$ es $F_1$ (equilibrado), $\beta=0.5$ prioriza Precisión y $\beta=2$ prioriza Recall. |
| **$d_{\cos}$** | Distancia coseno | $1 - \frac{\vec{x}\cdot\vec{y}}{\|\vec{x}\|\|\vec{y}\|}$. Vale `0` si dos textos son idénticos y `1` si no comparten vocabulario. |
| **$\uparrow$ / $\downarrow$** | Dirección óptima de métrica | `↑` indica que un valor más alto es mejor (*Silhouette*, *CH*, $Q$); `↓` indica que un valor más bajo es mejor (*Davies-Bouldin*, *SSE*, *MSE*). |
| **TF-IDF** | *Term Frequency – Inverse Document Frequency* | Ponderación que da mayor peso a palabras distintivas y menor peso a palabras repetidas en todo el corpus. |
| **PPMI** | *Positive Pointwise Mutual Information* | Mide cuántas veces co-ocurren dos palabras por encima de lo esperado por azar. |
| **SVD** | *Singular Value Decomposition* | Descomposición matricial (`TruncatedSVD`) usada para reducir dimensiones a 2D/3D y visualizar clústeres. |
| **UMAP** | *Uniform Manifold Approximation and Projection* | Reducción de dimensionalidad no lineal que conserva vecindades locales. |
| **DAE** | *Denoising Autoencoder* | Red neuronal no supervisada que aprende a reconstruir vectores limpios a partir de entradas con ruido. |
| **GMM** | *Gaussian Mixture Model* | Modelo probabilístico que asigna a cada mensaje una probabilidad de pertenencia a cada clúster. |
| **LOF** | *Local Outlier Factor* | Algoritmo de detección de anomalías basado en densidad local relativa. |
| **SSE** | *Sum of Squared Errors* | Inercia en k-Means: suma de distancias cuadráticas al centroide. |
| **ARI** | *Adjusted Rand Index* | Mide la estabilidad o concordancia entre dos particiones de clustering (usado en *bootstrap* de Leiden). |
| **NPMI** | *Normalized Pointwise Mutual Information* | Mide la coherencia semántica de las palabras clave de un clúster. |

---

## 8. Guía de Instalación y Ejecución Paso a Paso

### Paso 1: Requisitos
- Python **3.10 – 3.13** instalado y agregado al `PATH`.
- Git instalado.

### Paso 2: Clonar el repositorio
```powershell
git clone <URL_DE_TU_REPOSITORIO>
cd "Machine no supervisado"
```

### Paso 3: Crear y activar el entorno virtual

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Si PowerShell bloquea la activación, ejecuta una sola vez: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)*

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Paso 4: Instalar dependencias
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Paso 5: Entrenar (opcional) e iniciar la aplicación web
```powershell
# Opcional: entrenar DBSCAN desde consola y generar reports/graficas_dbscan.png
python src/train_dbscan.py --eps 0.42 --min-samples 6

# Iniciar el servidor web integrado (abre http://127.0.0.1:8000 automáticamente)
python src/main.py
```

Parámetros adicionales de `src/main.py`:
```powershell
python src/main.py --train              # Fuerza reentrenamiento de DBSCAN al arrancar
python src/main.py --port 8050          # Cambia el puerto del servidor
python src/main.py --no-browser         # Inicia sin abrir el navegador automáticamente
```
