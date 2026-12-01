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
   - **Entrenamiento**: Ajuste interactivo de `eps`, `min_samples`, vocabulario TF-IDF y n-gramas con visualización en vivo del pipeline.

## Ejecución rápida (PowerShell)

```powershell
# 1. Activar entorno virtual
.\.venv\Scripts\Activate.ps1

# 2. Entrenar modelo DBSCAN y generar gráficas PNG desde consola (opcional)
python src/train_dbscan.py --eps 0.42 --min-samples 4

# 3. Iniciar interfaz web (abre http://127.0.0.1:8000 automáticamente)
python src/main.py
```
