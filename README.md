# Síntesis de Pedidos de Restaurante con DBSCAN (Aprendizaje No Supervisado + NLP)

Proyecto de Machine Learning no supervisado en Python que procesa mensajes largos y coloquiales de clientes de un restaurante, separa automáticamente frases de cortesía/relleno de ítems de pedido usando **DBSCAN con distancia coseno**, y genera una comanda rápida de leer junto con un contrato JSON.

## Arquitectura del Pipeline

1. **Dataset sin etiquetas (`data/dataset/`)**: Reutiliza `train.json` y `val.json` (2,236 mensajes) extrayendo únicamente el campo `texto` e ignorando por completo las etiquetas de intención y BIO para mantener el entrenamiento 100% no supervisado.
2. **Segmentación y Vectorización (`src/dbscan_model.py`)**: Divide los mensajes en cláusulas y los vectoriza con `TfidfVectorizer` (unigramas y bigramas).
3. **Clustering basado en densidad (`DBSCAN`, `metric="cosine"`)**: Descubre clústeres de frases de cortesía/relleno, clústeres de productos del menú y aísla comentarios atípicos como ruido (`-1`).
4. **Emparejamiento y Tolerancia a Errores**: Perfilado automático contra `data/menu_ontology.json` + **Distancia de Levenshtein** para tolerar errores de tipeo (*hamburgesa*, *cervesa*, *sebolla*).
5. **Interfaz Web en Python (`src/web_ui.py` + `src/ui/index.html`)**:
   - **Analizador**: Síntesis en tiempo real, desglose por cláusula/clúster DBSCAN y contrato JSON.
   - **Métricas y Gráficas**: Proyección 2D (TruncatedSVD), composición Core/Borde/Ruido, curva k-Distance, sensibilidad de `eps` (Silhouette vs. Ruido) y panel PNG de Matplotlib (`reports/graficas_dbscan.png`).
   - **Entrenamiento**: Ajuste interactivo de `eps`, `min_samples`, vocabulario TF-IDF y n-gramas con grafo animado del pipeline y curvas en vivo.

---

## Guía de Instalación

### Requisitos previos
- **Python 3.10 o superior** (recomendado 3.11–3.13)
- **Git** (opcional, para clonar el repositorio)

### 1. Clonar o descargar el repositorio
```powershell
git clone <URL_DE_TU_REPOSITORIO>
cd "Machine no supervisado"
```

### 2. Crear y activar el entorno virtual

**En Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> Si PowerShell bloquea la ejecución de scripts locales, ejecuta una sola vez:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

**En Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verificar los archivos de datos
Asegúrate de contar con los archivos del dataset y catálogo en la carpeta `data/`:
- `data/menu_ontology.json`
- `data/dataset/train.json`
- `data/dataset/val.json`
- `data/dataset/test.json`

---

## Ejecución

### Entrenar el modelo desde consola (opcional)
Genera el modelo entrenado (`models/dbscan_modelo.joblib`), las métricas (`models/dbscan_metrics.json`) y el panel de gráficas (`reports/graficas_dbscan.png`):
```powershell
python src/train_dbscan.py --eps 0.42 --min-samples 6
```

### Iniciar la interfaz web
Levanta el servidor HTTP en Python puro y abre automáticamente `http://127.0.0.1:8000` (si el modelo aún no existe, lo entrena antes de iniciar):
```powershell
python src/main.py
```

Opciones útiles:
```powershell
# Forzar reentrenamiento antes de abrir la interfaz web
python src/main.py --train

# Cambiar puerto o evitar abrir el navegador automáticamente
python src/main.py --port 8050 --no-browser
```

Desde el botón **k-Means** del encabezado se abre su interfaz web, con el mismo estilo visual y sus secciones de análisis, métricas/gráficas y explorador/comparación. La lógica del modelo está en `src/kmeans_model.py` y reutiliza los datos de `data/`; el entrenamiento desde la web no escribe archivos generados.

---

## Documentación adicional
- Explicación detallada del modelo, grafo y métricas: `EXPLICACION_MODELO_DBSCAN.md`
- Justificación académica y bibliografía verificada: `BIBLIOGRAFIA_DBSCAN.md`
