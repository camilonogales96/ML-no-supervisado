# Documentación Técnica: Síntesis de Pedidos de Restaurante con DBSCAN (Aprendizaje No Supervisado + NLP)

Este documento explica el funcionamiento paso a paso del modelo **DBSCAN** implementado en Python, el flujo de entrenamiento capa por capa, la arquitectura de inferencia, la ubicación exacta de cada componente en el código y el significado de las métricas obtenidas.

---

## 1. Arquitectura General del Pipeline

```mermaid
flowchart LR
    A["Corpus sin etiquetas<br/>(train.json + val.json)"] --> B["1. Segmentación<br/>en Cláusulas"]
    B --> C["2. Vectorización<br/>TF-IDF (1,2)"]
    C --> D["3. Vecindad Coseno<br/>y Curva k-Distance"]
    D --> E["4. Clustering<br/>DBSCAN (Core/Borde/-1)"]
    E --> F["5. SVD 2D + Perfilado<br/>contra Menú (Levenshtein)"]
    F --> G["Comanda Rápida<br/>+ Contrato JSON"]
    F -. "Barrido de sensibilidad eps<br/>(Silhouette vs. % Ruido)" .-> D
```

---

## 2. Cómo funciona el entrenamiento (capa por capa del grafo)

El entrenamiento es **100% no supervisado**: extrae únicamente el campo `texto` de `data/dataset/train.json` y `data/dataset/val.json` (2,236 mensajes) e ignora todas las etiquetas de intención y BIO. Cada capa del grafo animado en la pestaña **Entrenamiento** corresponde a una etapa real dentro de `SintetizadorPedidosDBSCAN.entrenar()` (`src/dbscan_model.py`):

1. **Capa 1 · Cláusulas (`c₁`–`c₄` — Segmentación):**
   - Divide cada mensaje largo en frases cortas usando puntuación, conectores (*y, también, además*) y prefijos/sufijos de cortesía (*"hola caserito"*, *"quisiera pedir"*, *"por favor"*, *"muchas gracias"*, *"dios se lo pague"*).
   - Resultado sobre el dataset actual: los 2,236 mensajes se segmentan en **7,329 cláusulas** independientes para que DBSCAN agrupe saludos por un lado y productos por otro.
2. **Capa 2 · TF-IDF (`v₁`–`v₅` — Vectorización):**
   - Transforma cada cláusula en un vector numérico disperso mediante `TfidfVectorizer(max_features=1000, ngram_range=(1, 2), sublinear_tf=True)`.
   - Los bigramas `(1, 2)` preservan expresiones compuestas como `"hamburguesa doble"`, `"hamburguesa simple"` o `"aros de cebolla"`.
3. **Capa 3 · Vecindad Coseno (`d₁`–`d₆` — Distancia y *k-Distance*):**
   - Calcula distancias entre vectores con **Distancia Coseno**:
     $$d_{\cos}(\vec{x}, \vec{y}) = 1 - \frac{\vec{x} \cdot \vec{y}}{\|\vec{x}\|\|\vec{y}\|}$$
   - Esta métrica es ideal para NLP porque compara orientación semántica sin verse afectada por la longitud del texto.
   - Con `NearestNeighbors(n_neighbors=min_samples, metric="cosine")` genera la **curva k-Distance** (distancia al vecino $k$ más cercano ordenada de menor a mayor), utilizada para elegir el radio `eps`.
4. **Nodo derecho · Barrido de sensibilidad (`eps / Sil` — Retroalimentación):**
   - Ejecuta DBSCAN en 9 valores candidatos de `eps` (entre `0.15` y `0.75`) registrando el número de clústeres, el `% de ruido` y el `Silhouette Score` para visualizar la sensibilidad de DBSCAN a sus hiperparámetros.
5. **Capa 4 · DBSCAN (`CR₁`, `CR₂`, `BRD`, `CR₃`, `RUI` — Densidad):**
   - Ajusta `DBSCAN(eps=0.42, min_samples=6, metric="cosine")` sobre las 7,329 cláusulas y clasifica cada punto en:
     - **Core (Núcleo):** tiene al menos `min_samples` vecinos dentro del radio `eps`.
     - **Borde:** está dentro del radio `eps` de un punto Core, pero no alcanza `min_samples` vecinos propios.
     - **Ruido (`-1`):** no pertenece a ninguna región densa (consultas, frases únicas o notas atípicas).
6. **Capa 5 · Clústeres + Perfilado (`PRO₁`, `PRO₂`, `CORT`, `-1`):**
   - Proyecta los vectores a 2 dimensiones con `TruncatedSVD(n_components=2)` para construir el gráfico de dispersión 2D.
   - Perfila automáticamente cada clúster descubierto comparando sus cláusulas contra `data/menu_ontology.json` (coincidencia exacta + **Distancia de Levenshtein**):
     - Alta coincidencia con el menú → **Clúster de Producto**.
     - Baja coincidencia → **Clúster de Cortesía / Relleno** (se descarta al sintetizar).

---

## 3. Cómo funciona la inferencia (síntesis de un pedido nuevo)

Al analizar un mensaje nuevo en la pestaña **Analizador**, el método `procesar_mensaje()` (`src/dbscan_model.py`) ejecuta:

1. **Segmentación:** Parte el mensaje en cláusulas cortas.
2. **Asignación a DBSCAN (`_asignar_cluster_nuevo`):** Vectoriza cada cláusula con el `TfidfVectorizer` ajustado y calcula la distancia coseno contra todos los **puntos Core** del entrenamiento. Si $d_{\cos} \le \varepsilon$, hereda el clúster del núcleo más cercano (`core` o `borde`); en caso contrario se etiqueta como `Ruido (-1)`.
3. **Filtrado y tolerancia a errores:** Descarta las cláusulas que caen en clústeres de cortesía/relleno y retiene las que corresponden a ítems del menú, tolerando errores ortográficos (*hamburgesa*, *cervesa*, *sebolla*) mediante **Distancia de Levenshtein** (`distancia_levenshtein`).
4. **Estructuración:** Extrae cantidades (`_extraer_cantidad`), exclusiones y adiciones (`_extraer_modificadores`) y genera la **comanda rápida de cocina**, el **contrato JSON** y el **porcentaje de reducción de lectura**.

---

## 4. Mapa del Código (dónde está cada componente)

| Componente | Archivo y Líneas | Responsabilidad |
| :--- | :--- | :--- |
| Normalización y Levenshtein | `src/dbscan_model.py` (L86–L112) | Limpieza de texto y distancia de edición entre cadenas |
| Segmentación en cláusulas | `src/dbscan_model.py` (L115–L160) | Separa saludos, muletillas, cortesía e ítems de pedido |
| Entrenamiento DBSCAN + métricas | `src/dbscan_model.py` (L324–L596) | TF-IDF, k-Distance, barrido `eps`, DBSCAN, SVD 2D y métricas |
| Inferencia y comanda | `src/dbscan_model.py` (L598–L735) | Asignación a núcleo más cercano, extracción y JSON |
| Exportación de gráficas PNG | `src/dbscan_model.py` (L748–L824) | Genera el panel 2×2 en `reports/graficas_dbscan.png` |
| Carga sin etiquetas y CLI | `src/train_dbscan.py` (L22–L90) | Lee solo `texto` de `train.json + val.json` y guarda `.joblib` |
| Servidor web Python + hilo en vivo | `src/web_ui.py` (L39–L337) | API REST (`/api/predict`, `/api/status`, `/api/train/start`, `/api/plots/png`) |
| Interfaz web y grafo SVG | `src/ui/index.html` | 3 pestañas, scatter SVD, curvas y grafo animado `renderPipelineGraph` |
| Punto de entrada | `src/main.py` | Entrena si falta el modelo y abre `http://127.0.0.1:8000` |
| Ontología y dataset | `data/menu_ontology.json`, `data/dataset/` | Catálogo de 13 productos y corpus de mensajes |

---

## 5. Qué representa cada métrica

Al tratarse de **aprendizaje no supervisado**, la evaluación durante el entrenamiento no utiliza matriz de confusión ni *accuracy*, sino métricas intrínsecas de calidad de clustering y una métrica operativa del negocio:

| Métrica | Rango / Criterio | Valor obtenido (`eps=0.42, min=6`) | Qué representa |
| :--- | :--- | :--- | :--- |
| **Silhouette Score** | `-1` a `1` (mayor es mejor) | `0.6658` | Mide cohesión intra-clúster vs. separación inter-clúster con distancia coseno (sin ruido). Valores cercanos a `0.7` indican grupos bien diferenciados. |
| **Davies-Bouldin Index** | `≥ 0` (menor es mejor) | `3.2823` | Relación entre la dispersión interna de cada clúster y la distancia entre centroides. Cuanto más bajo, menor solapamiento entre grupos. |
| **Calinski-Harabasz Index** | `> 0` (mayor es mejor) | `2826.2` | Razón entre la varianza *entre* clústeres y la varianza *dentro* de cada clúster. Valores altos reflejan grupos compactos y separados. |
| **Puntos Core / Borde** | Conteo de cláusulas | `5,457` / `613` | *Core*: patrones densos y repetitivos (saludos típicos y productos frecuentes). *Borde*: variantes menos frecuentes conectadas a un núcleo. |
| **Puntos Ruido (`-1`)** | `%` del total de cláusulas | `1,259` (`17.18%`) | Frases únicas, consultas o notas atípicas que DBSCAN aísla automáticamente sin contaminar los clústeres principales. |
| **Curva k-Distance** | Gráfica de codo | Línea de corte en `eps=0.42` | Distancia coseno al `min_samples`-ésimo vecino ordenada ascendentemente; el "codo" indica el radio `eps` adecuado. |
| **Reducción de lectura** | `0%` a `100%` (mayor es mejor) | `61.11%` | Porcentaje promedio de caracteres eliminados entre el mensaje original del cliente y la comanda sintetizada final. |

---

## 6. Comandos de ejecución (PowerShell)

```powershell
# 1. Activar entorno virtual
.\.venv\Scripts\Activate.ps1

# 2. Entrenar desde consola (opcional, genera modelo y reports/graficas_dbscan.png)
python src/train_dbscan.py --eps 0.42 --min-samples 6

# 3. Iniciar servidor web en http://127.0.0.1:8000
python src/main.py
```
