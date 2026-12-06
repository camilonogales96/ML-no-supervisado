# Gestor de Pedidos · Suite de Aprendizaje No Supervisado (NLP)

Proyecto integrado de **Machine Learning No Supervisado + Procesamiento de Lenguaje Natural (NLP)** en Python que procesa mensajes largos y coloquiales de clientes de un restaurante, agrupa patrones de texto **sin etiquetas** y sintetiza comandas rápidas de leer.

Integra **3 modelos no supervisados** en una sola interfaz web Python (`http://127.0.0.1:8000`) con **4 pestañas principales**:
1. **DBSCAN** (`romane-camilo`) — Clustering por densidad sobre cláusulas (`TF-IDF` + distancia coseno + Levenshtein + **gráfica de densidad local**).
2. **k-Means** (`ricardo-alex`) — Clustering por particiones sobre mensajes (`TF-IDF` + `SVD 3D` + barrido $k=3..6$).
3. **Leiden** (`jhoan-franklin`) — Comunidades sobre grafo $k$-NN (`PPMI+SVD` + `FastText` + rasgos estructurales + `UMAP` + `Denoising Autoencoder` + `Leiden` + `GMM` + `LOF`).
4. **Comparativa** — Panel unificado de métricas, gráficas comparativas lado a lado y prueba simultánea de un mismo mensaje en los 3 modelos.

Cada modelo cuenta con las 3 subpestañas: **Analizador**, **Dataset y Modelo** y **Entrenamiento**.

---

## Guía de Instalación

### Requisitos previos
- **Python 3.10 a 3.13**
- **Git** (opcional, para clonar el repositorio)

### 1. Clonar el repositorio y entrar a la carpeta
```powershell
git clone <URL_DE_TU_REPOSITORIO>
cd "Machine no supervisado"
```

### 2. Crear y activar el entorno virtual

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> Si PowerShell bloquea scripts locales, ejecuta una sola vez:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar todas las dependencias
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(Instala `numpy`, `scipy`, `pandas`, `scikit-learn`, `umap-learn`, `igraph`, `leidenalg`, `joblib`, `matplotlib`, `seaborn`, `tqdm` y `torch`).*

### 4. Verificar archivos de datos y modelos
Asegúrate de contar con:
- `data/menu_ontology.json` y `data/raw/menu_ontology.json`
- `data/dataset/train.json`, `val.json`, `test.json`, `dataset_pedidos_lote1.csv`
- Artefactos preentrenados en `models/` (si falta el de DBSCAN, se entrena automáticamente al iniciar).

---

## Ejecución

### Iniciar la interfaz web integrada (recomendado)
```powershell
python src/main.py
```
Abre automáticamente `http://127.0.0.1:8000` con las 4 pestañas (**DBSCAN**, **k-Means**, **Leiden** y **Comparativa**).

### Opciones útiles
```powershell
# Forzar reentrenamiento de DBSCAN antes de abrir la web
python src/main.py --train

# Usar otro puerto o no abrir el navegador automáticamente
python src/main.py --port 8050 --no-browser

# Entrenar DBSCAN desde consola con hiperparámetros propios
python src/train_dbscan.py --eps 0.42 --min-samples 6
```

---

## Documentación detallada
- Guía técnica completa del proyecto integrado (modelos, código, estructura, dependencias, métricas, gráficas, símbolos e instalación): **[DOCUMENTACION_PROYECTO_INTEGRADO.md](DOCUMENTACION_PROYECTO_INTEGRADO.md)**
- Detalle específico de DBSCAN: [EXPLICACION_MODELO_DBSCAN.md](EXPLICACION_MODELO_DBSCAN.md)
- Bibliografía verificada de DBSCAN: [BIBLIOGRAFIA_DBSCAN.md](BIBLIOGRAFIA_DBSCAN.md)
