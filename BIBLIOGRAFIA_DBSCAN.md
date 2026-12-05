# Justificación y Bibliografía de Referencia · Modelo DBSCAN (NLP)

## 1. Por qué se eligió DBSCAN para la síntesis de pedidos de restaurante

Se seleccionó **DBSCAN (*Density-Based Spatial Clustering of Applications with Noise*)** con métrica de **distancia coseno** por cinco motivos técnicos alineados con el problema:

1. **No exige definir $k$ previamente:** En mensajes de clientes no se conoce de antemano cuántos grupos de saludos, muletillas, combinaciones de productos o variantes regionales existen; DBSCAN descubre los clústeres automáticamente por densidad.
2. **Aislamiento nativo de ruido y *outliers* (`-1`):** Notas únicas, consultas o comentarios atípicos se etiquetan como ruido (`-1`) en lugar de forzarse dentro de un grupo de productos (como ocurre en *k-Means*).
3. **Clústeres de formas y densidades heterogéneas:** Las frases de cortesía forman grupos compactos muy repetitivos, mientras que las descripciones de ítems y modificadores son más dispersas; DBSCAN no asume geometrías esféricas.
4. **Compatibilidad directa con distancia coseno sobre TF-IDF:** Permite agrupar cláusulas textuales según orientación semántica sin sesgo por la longitud del texto, calibrando el radio $\varepsilon$ con la **curva *k-Distance***.
5. **Mejor escalabilidad que el clustering jerárquico clásico ($\ge O(n^2)$):** Procesa miles de cláusulas con bajo consumo de memoria y permite evaluar métricas intrínsecas (*Silhouette*, *Davies-Bouldin*, *Calinski-Harabasz*).

---

## 2. Bibliografía de Referencia (Formato APA 7.ª edición)

Todos los enlaces y registros DOI fueron verificados mediante peticiones HTTP y resolución oficial en Crossref.

### A. Algoritmo DBSCAN y Minería de Datos

1. **Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996).** A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD-96)*, 226–231. AAAI Press.
   - PDF oficial AAAI (verificado `200 OK`): https://cdn.aaai.org/KDD/1996/KDD96-037.pdf

2. **Schubert, E., Sander, J., Ester, M., Kriegel, H.-P., & Xu, X. (2017).** DBSCAN revisited, revisited: Why and how you should (still) use DBSCAN. *ACM Transactions on Database Systems (TODS)*, 42(3), Article 19, 1–21.
   - DOI oficial ACM (resuelto en Crossref `200 OK`): https://doi.org/10.1145/3068335

3. **Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019).** *Introduction to Data Mining* (2.ª ed.). Pearson.
   - Sitio oficial del libro (verificado `200 OK`): https://www-users.cse.umn.edu/~kumar001/dmbook/index.php

---

### B. Procesamiento de Lenguaje Natural, TF-IDF, Similitud Coseno y Levenshtein

4. **Manning, C. D., Raghavan, P., & Schütze, H. (2008).** *Introduction to Information Retrieval*. Cambridge University Press.
   - Cambridge University Press (verificado `200 OK`): https://www.cambridge.org/core/books/introduction-to-information-retrieval/669D108D20F556C5C30957D63B5AB65C

5. **Salton, G., & Buckley, C. (1988).** Term-weighting approaches in automatic text retrieval. *Information Processing & Management*, 24(5), 513–523.
   - DOI oficial Elsevier (verificado `200 OK`): https://doi.org/10.1016/0306-4573(88)90021-0

6. **Levenshtein, V. I. (1966).** Binary codes capable of correcting deletions, insertions, and reversals. *Soviet Physics Doklady*, 10(8), 707–710.
   - Referencia formal NIST (verificado `200 OK`): https://xlinux.nist.gov/dads/HTML/Levenshtein.html

---

### C. Métricas de Evaluación No Supervisada e Implementación

7. **Rousseeuw, P. J. (1987).** Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
   - DOI oficial Elsevier (verificado `200 OK`): https://doi.org/10.1016/0377-0427(87)90125-7

8. **Davies, D. L., & Bouldin, D. W. (1979).** A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227.
   - DOI oficial IEEE Xplore (resuelto en Crossref `200 OK`): https://doi.org/10.1109/TPAMI.1979.4766909

9. **Caliński, T., & Harabasz, J. (1974).** A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27.
   - DOI oficial Taylor & Francis (resuelto en Crossref `200 OK`): https://doi.org/10.1080/03610927408827101

10. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011).** Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
    - Artículo oficial JMLR (verificado `200 OK`): https://jmlr.org/papers/v12/pedregosa11a.html
    - Documentación oficial `DBSCAN` (verificado `200 OK`): https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html
    - Guía oficial de Clustering y Métricas (verificado `200 OK`): https://scikit-learn.org/stable/modules/clustering.html
