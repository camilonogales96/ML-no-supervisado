"""Modelo de Aprendizaje No Supervisado con DBSCAN para síntesis de pedidos NLP.

Pipeline 100% no supervisado apoyado en:
1. Segmentación de mensajes en cláusulas (separando cortesía de ítems).
2. Vectorización TF-IDF + Similitud de Coseno.
3. Clustering basado en densidad con DBSCAN (núcleo, borde y ruido -1).
4. Perfilado automático de clústeres contra el catálogo del menú.
5. Distancia de Levenshtein para tolerancia a errores de tipeo.
"""

import json
import os
import re
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity
from sklearn.neighbors import NearestNeighbors


PREFIJOS_CORTESIA = [
    r"hola caserito buenas",
    r"hola caserito",
    r"buenas tardes",
    r"buenas noches",
    r"buenos dias",
    r"buen dia",
    r"hola buenas",
    r"hola amigo",
    r"hola",
    r"buenas",
    r"que tal",
    r"disculpe la molestia",
    r"disculpa que te moleste",
    r"disculpa",
    r"dios se lo pague",
    r"quisiera pedir si todavia atienden",
    r"quiero pedir si todavia atienden",
    r"me gustaria pedir",
    r"quisiera pedir",
    r"quiero pedir",
    r"quisiera ordenar",
    r"quiero ordenar",
    r"por favor me puedes preparar",
    r"necesito pedir para llevar",
    r"me mandas por favor",
    r"me regalas por favor",
    r"ponme por favor",
    r"te hago un pedido",
    r"me pones",
    r"me das",
    r"me da",
    r"regalame",
    r"dame",
    r"ponme",
    r"quiero",
    r"necesito",
    r"muchas gracias por su atencion",
    r"gracias de antemano",
    r"por favor y gracias",
    r"muchas gracias",
    r"mil gracias",
    r"porfa gracias",
    r"por favor",
    r"gracias",
    r"porfa",
    r"xfa",
]


def normalizar_texto(texto: str) -> str:
    """Convierte a minúsculas, elimina tildes y normaliza espacios."""
    texto = texto.lower().strip()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(ch for ch in texto if unicodedata.category(ch) != "Mn")
    texto = re.sub(r"[^a-z0-9\s\-]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def distancia_levenshtein(a: str, b: str) -> int:
    """Distancia de edición (Levenshtein) entre dos cadenas."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            costo = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + costo))
        prev = curr
    return prev[-1]


def _singularizar_palabra(pal: str) -> str:
    """Reduce plurales simples en español para emparejar variantes no vistas."""
    if len(pal) <= 4:
        return pal
    if pal.endswith("ces") and len(pal) > 5:
        return pal[:-3] + "z"
    if pal.endswith("es") and len(pal) > 5 and pal[-3] not in "aeiou":
        return pal[:-2]
    if pal.endswith("s") and not pal.endswith("ss"):
        return pal[:-1]
    return pal


def _singularizar_frase(texto: str) -> str:
    return " ".join(_singularizar_palabra(p) for p in texto.split())


PRODUCTOS_DOMINIO_EXTRA: Dict[str, Dict[str, Any]] = {
    "Hamburguesa Simple": {
        "categoria": "hamburguesas",
        "precio": 5.0,
        "sinonimos": [
            "hamburguesa simple", "hamburguesas simples", "hamburguesa clasica",
            "hamburguesita", "hamburguesitas", "hamburguesa", "hamburguesas",
            "burger", "burgers",
        ],
    },
    "Hamburguesa Doble": {
        "categoria": "hamburguesas",
        "precio": 7.5,
        "sinonimos": [
            "hamburguesa doble", "hamburguesas dobles", "doble burger",
            "burger doble", "hamburguesa con doble carne", "doble carne",
        ],
    },
    "Cheeseburger": {
        "categoria": "hamburguesas",
        "precio": 6.0,
        "sinonimos": [
            "cheeseburger", "cheeseburgers", "hamburguesa con queso",
            "hamburguesa de queso", "hamburguesas con queso", "hamburguesas de queso",
            "burger con queso",
        ],
    },
    "Hamburguesa Especial": {
        "categoria": "hamburguesas",
        "precio": 8.5,
        "sinonimos": [
            "hamburguesa especial", "hamburguesas especiales",
            "burger especial", "la especial", "hamburguesa completa",
        ],
    },
    "Pizza Pepperoni": {
        "categoria": "pizzas",
        "precio": 9.0,
        "sinonimos": [
            "pizza pepperoni", "pizzas pepperoni", "pizza de pepperoni", "pepperoni",
        ],
    },
    "Pizza Margarita": {
        "categoria": "pizzas",
        "precio": 8.0,
        "sinonimos": [
            "pizza margarita", "pizzas margarita", "pizza margarta", "margarita",
        ],
    },
    "Alitas": {
        "categoria": "acompanamientos",
        "precio": 4.5,
        "sinonimos": ["alitas de pollo", "alitas", "wings", "alas"],
    },
    "Papas Fritas": {
        "categoria": "acompanamientos",
        "precio": 2.5,
        "sinonimos": [
            "papas fritas", "patatas fritas", "papas regulares",
            "papas", "patatas", "papitas", "papita",
        ],
    },
    "Papas Rústicas": {
        "categoria": "acompanamientos",
        "precio": 3.0,
        "sinonimos": ["papas rusticas", "patatas rusticas", "papas al horno", "papas especiadas"],
    },
    "Aros de Cebolla": {
        "categoria": "acompanamientos",
        "precio": 3.0,
        "sinonimos": ["aros de cebolla", "anillos de cebolla", "aros"],
    },
    "Nuggets de Pollo": {
        "categoria": "acompanamientos",
        "precio": 3.5,
        "sinonimos": ["nuggets de pollo", "nuggets", "trocitos de pollo"],
    },
    "Coca-Cola 500ml": {
        "categoria": "bebidas",
        "precio": 2.0,
        "sinonimos": [
            "coca cola", "coca-cola", "coca zero", "coca light",
            "coca", "cocas", "gaseosa negra", "gaseosas negras",
        ],
    },
    "Fanta 500ml": {
        "categoria": "bebidas",
        "precio": 2.0,
        "sinonimos": ["fanta naranja", "refresco de naranja", "fanta", "fantas"],
    },
    "Sprite": {
        "categoria": "bebidas",
        "precio": 2.0,
        "sinonimos": ["refresco lima limon", "refrescos lima limon", "sprite", "sprites"],
    },
    "Agua 500ml": {
        "categoria": "bebidas",
        "precio": 1.5,
        "sinonimos": [
            "agua mineral", "agua sin gas", "agua con gas", "botella de agua",
            "agua", "aguas", "aguita", "aguitas",
        ],
    },
    "Cerveza": {
        "categoria": "bebidas",
        "precio": 3.0,
        "sinonimos": [
            "lata de cerveza", "cerveza", "cervezas", "cervesa", "cervesas",
            "birra", "birras", "chela", "chelas",
        ],
    },
    "Brownie": {
        "categoria": "postres",
        "precio": 3.0,
        "sinonimos": ["brownie", "brownies"],
    },
    "Helado": {
        "categoria": "postres",
        "precio": 2.5,
        "sinonimos": ["helado", "helados"],
    },
}

UNIDADES_CANONICAS: Dict[str, str] = {
    "porcion": "porcion",
    "porciones": "porcion",
    "orden": "orden",
    "ordenes": "orden",
    "vaso": "vaso",
    "vasos": "vaso",
    "lata": "lata",
    "latas": "lata",
    "botella": "botella",
    "botellas": "botella",
    "combo": "combo",
    "combos": "combo",
    "caja": "caja",
    "cajas": "caja",
    "pieza": "pieza",
    "piezas": "pieza",
}

MULTIPLICADORES_CONTADORES: Dict[str, int] = {
    "un": 1, "uno": 1, "una": 1,
    "dos": 2, "par": 2, "doble": 2,
    "tres": 3, "triple": 3,
    "cuatro": 4, "cuadruple": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8,
    "nueve": 9, "diez": 10, "once": 11, "doce": 12, "docena": 12,
}


def segmentar_en_clausulas(texto: str) -> List[str]:
    """Divide un mensaje largo en cláusulas cortas para agruparlas con DBSCAN."""
    bruto = texto.strip()
    if not bruto:
        return []

    # 1. Separar por signos de puntuación fuertes y saltos de línea
    trozos = re.split(r"[,;.\n!?¿¡]+", bruto)

    # 2. Separar por conectores de enumeración (" y ", " también ", " además ")
    intermedios: List[str] = []
    for trozo in trozos:
        t = trozo.strip()
        if not t:
            continue
        sub = re.split(r"\s+(?:y|tambien|también|ademas|además)\s+", t, flags=re.IGNORECASE)
        intermedios.extend(s.strip() for s in sub if s.strip())

    # 3. Extraer prefijos/sufijos de cortesía o intención de pedido como cláusulas aparte
    patron_ordenado = sorted(PREFIJOS_CORTESIA, key=len, reverse=True)
    regex_inicio = re.compile(r"^(" + "|".join(patron_ordenado) + r")\b\s*(.*)$", re.IGNORECASE)
    regex_fin = re.compile(r"^(.*?)\s*\b(" + "|".join(patron_ordenado) + r")$", re.IGNORECASE)

    clausulas: List[str] = []
    for frag in intermedios:
        actual = frag.strip()
        # Extraer posibles múltiples prefijos (ej. "Hola quisiera pedir 2 burgers")
        for _ in range(3):
            norm = normalizar_texto(actual)
            m = regex_inicio.match(norm)
            if m and m.group(2).strip():
                clausulas.append(m.group(1).strip())
                actual = m.group(2).strip()
            else:
                break

        # Extraer sufijo de cortesía si quedó pegado al final
        norm_final = normalizar_texto(actual)
        m_fin = regex_fin.match(norm_final)
        if m_fin and m_fin.group(1).strip():
            clausulas.append(m_fin.group(1).strip())
            clausulas.append(m_fin.group(2).strip())
        elif norm_final:
            clausulas.append(norm_final)

    return [c for c in clausulas if len(c) >= 2]


class SintetizadorPedidosDBSCAN:
    """Modelo no supervisado basado en TF-IDF + DBSCAN (distancia coseno)."""

    def __init__(
        self,
        ontologia: Dict[str, Any],
        eps: float = 0.42,
        min_samples: int = 4,
        max_features: int = 800,
        ngram_max: int = 2,
    ):
        self.ontologia = ontologia
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.max_features = int(max_features)
        self.ngram_max = int(ngram_max)

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.dbscan: Optional[DBSCAN] = None
        self.svd: Optional[TruncatedSVD] = None

        self.corpus_clausulas: List[str] = []
        self.corpus_vectores = None
        self.core_indices: np.ndarray = np.array([], dtype=int)
        self.core_vectores = None
        self.core_labels: np.ndarray = np.array([], dtype=int)

        self.cluster_profiles: Dict[int, Dict[str, Any]] = {}
        self.metrics: Dict[str, Any] = {}
        self._productos_planos: List[Dict[str, Any]] = self._construir_catalogo()

    def _construir_catalogo(self) -> List[Dict[str, Any]]:
        por_nombre: Dict[str, Dict[str, Any]] = {}

        def _nombre_canon(nombre_raw: str) -> str:
            if nombre_raw == "Coca Cola":
                return "Coca-Cola 500ml"
            if nombre_raw == "Fanta":
                return "Fanta 500ml"
            if nombre_raw == "Agua Mineral":
                return "Agua 500ml"
            return nombre_raw

        # 1. Cargar ontología JSON (evitando que "porcion de papas" eclipse unidad+producto)
        for cat, items in self.ontologia.get("categorias", {}).items():
            for prod in items:
                nombre = _nombre_canon(prod["nombre"])
                entry = por_nombre.setdefault(
                    nombre,
                    {
                        "id": prod["id"],
                        "categoria": cat,
                        "nombre": nombre,
                        "precio": prod.get("precio", 0.0),
                        "sinonimos_set": set(),
                    },
                )
                for s in [nombre] + list(prod.get("sinonimos", [])):
                    s_norm = normalizar_texto(s)
                    if s_norm and not s_norm.startswith("porcion de "):
                        entry["sinonimos_set"].add(s_norm)

        # 2. Completar con catálogo y plurales/regionalismos del dominio
        for nombre, meta in PRODUCTOS_DOMINIO_EXTRA.items():
            entry = por_nombre.setdefault(
                nombre,
                {
                    "id": normalizar_texto(nombre).replace(" ", "_"),
                    "categoria": meta["categoria"],
                    "nombre": nombre,
                    "precio": meta["precio"],
                    "sinonimos_set": set(),
                },
            )
            for s in [nombre] + meta["sinonimos"]:
                s_norm = normalizar_texto(s)
                if s_norm:
                    entry["sinonimos_set"].add(s_norm)

        catalogo: List[Dict[str, Any]] = []
        for entry in por_nombre.values():
            catalogo.append(
                {
                    "id": entry["id"],
                    "categoria": entry["categoria"],
                    "nombre": entry["nombre"],
                    "precio": entry["precio"],
                    "sinonimos": sorted(entry["sinonimos_set"], key=len, reverse=True),
                }
            )
        return catalogo

    def _buscar_producto_en_clausula(
        self, clausula_norm: str
    ) -> Tuple[Optional[Dict[str, Any]], float, str, Optional[Tuple[int, int]]]:
        """Empareja una cláusula con el menú usando coincidencia exacta, singularización y Levenshtein."""
        tokens = clausula_norm.split()
        clausula_sing = _singularizar_frase(clausula_norm)

        # 1. Coincidencia exacta (priorizando el sinónimo más largo, ej. "hamburguesas dobles" > "hamburguesas")
        mejor_prod = None
        mejor_score = 0.0
        mejor_span: Optional[Tuple[int, int]] = None
        metodo = "ninguno"

        for prod in self._productos_planos:
            for sin in prod["sinonimos"]:
                m = re.search(r"\b" + re.escape(sin) + r"\b", clausula_norm)
                if m:
                    score = 1.0 + (len(sin) / 100.0) + (len(sin.split()) * 0.2)
                    if score > mejor_score:
                        mejor_score = score
                        mejor_prod = prod
                        mejor_span = (m.start(), m.end())
                        metodo = "exacto"

        if mejor_prod is not None:
            return mejor_prod, min(1.0, mejor_score), metodo, mejor_span

        # 2. Coincidencia tras singularización (ej. "hamburguesas dobles" -> "hamburguesa doble")
        for prod in self._productos_planos:
            for sin in prod["sinonimos"]:
                sin_sing = _singularizar_frase(sin)
                m = re.search(r"\b" + re.escape(sin_sing) + r"\b", clausula_sing)
                if m:
                    score = 1.0 + (len(sin_sing) / 100.0) + (len(sin_sing.split()) * 0.2)
                    if score > mejor_score:
                        mejor_score = score
                        mejor_prod = prod
                        # Mapear posición aproximada en tokens al texto normalizado
                        n_words_before = len(clausula_sing[: m.start()].split())
                        n_words_match = len(sin_sing.split())
                        start_char = len(" ".join(tokens[:n_words_before])) + (1 if n_words_before > 0 else 0)
                        end_char = len(" ".join(tokens[: n_words_before + n_words_match]))
                        mejor_span = (start_char, end_char)
                        metodo = "plural_normalizado"

        if mejor_prod is not None:
            return mejor_prod, min(1.0, mejor_score), metodo, mejor_span

        # 3. Tolerancia a errores de tipeo con Levenshtein (priorizando sinónimos multipalabra)
        mejor_sim_lev = 0.0
        for prod in self._productos_planos:
            for sin in prod["sinonimos"]:
                sin_tokens = sin.split()
                if len(sin_tokens) >= 2:
                    n = len(sin_tokens)
                    for i in range(max(0, len(tokens) - n + 1)):
                        ventana = " ".join(tokens[i : i + n])
                        dist = distancia_levenshtein(ventana, sin)
                        max_len = max(len(ventana), len(sin))
                        sim = 1.0 - (dist / max_len)
                        # Bonus por multipalabra para no degradar "hamburgesas dobles" a "hamburguesa"
                        score_adj = sim + 0.15
                        if dist <= 2 and sim >= 0.74 and score_adj > mejor_sim_lev:
                            mejor_sim_lev = score_adj
                            mejor_prod = prod
                            s_ch = len(" ".join(tokens[:i])) + (1 if i > 0 else 0)
                            e_ch = len(" ".join(tokens[: i + n]))
                            mejor_span = (s_ch, e_ch)
                            metodo = f"levenshtein(d={dist})"

        for prod in self._productos_planos:
            for sin in prod["sinonimos"]:
                sin_tokens = sin.split()
                if len(sin_tokens) == 1 and len(sin) >= 4:
                    for i, tok in enumerate(tokens):
                        if len(tok) < 4:
                            continue
                        dist = distancia_levenshtein(tok, sin)
                        max_len = max(len(tok), len(sin))
                        sim = 1.0 - (dist / max_len)
                        if dist <= 2 and sim >= 0.72 and sim > mejor_sim_lev:
                            mejor_sim_lev = sim
                            mejor_prod = prod
                            s_ch = len(" ".join(tokens[:i])) + (1 if i > 0 else 0)
                            e_ch = len(" ".join(tokens[: i + 1]))
                            mejor_span = (s_ch, e_ch)
                            metodo = f"levenshtein(d={dist})"

        return mejor_prod, round(min(1.0, mejor_sim_lev), 4), metodo, mejor_span

    def _extraer_cantidad_y_unidad(
        self, clausula_norm: str, span_producto: Optional[Tuple[int, int]]
    ) -> Tuple[int, Optional[str]]:
        """Extrae cantidad/multiplicador (dos, doble, triple, media docena) y unidad (porcion, orden, etc.)."""
        izq = clausula_norm[: span_producto[0]].strip() if span_producto else clausula_norm
        unidad: Optional[str] = None
        cant = 1

        # 1. Detectar unidad inmediatamente antes del producto (ej. "doble porcion de", "2 ordenes de")
        patron_unidades = "|".join(re.escape(u) for u in sorted(UNIDADES_CANONICAS.keys(), key=len, reverse=True))
        m_unit = re.search(rf"\b({patron_unidades})(?:\s+de)?$", izq)
        if m_unit:
            unidad = UNIDADES_CANONICAS[m_unit.group(1)]
            izq_cant = izq[: m_unit.start()].strip()
        else:
            izq_cant = izq

        # 2. Detectar multiplicadores compuestos ("media docena de", "un par de")
        if re.search(r"\bmedia\s+docena(?:\s+de)?$", izq_cant):
            return 6, unidad
        if re.search(r"\b(?:un\s+)?par(?:\s+de)?$", izq_cant):
            return 2, unidad

        # 3. Buscar último número o contador léxico en el contexto izquierdo
        # (quitando un posible "de" final en construcciones como "doble de papas")
        izq_limpio = re.sub(r"\s+de$", "", izq_cant).strip()
        toks_izq = re.findall(r"\b[a-z0-9]+\b", izq_limpio)
        mapa = dict(MULTIPLICADORES_CONTADORES)
        for k, v in self.ontologia.get("cantidades_lexicas", {}).items():
            mapa[normalizar_texto(str(k))] = int(v)

        if toks_izq:
            ultimo = toks_izq[-1]
            if ultimo.isdigit():
                val = int(ultimo)
                if 1 <= val <= 30:
                    cant = val
            elif ultimo in mapa:
                cant = int(mapa[ultimo])

        return cant, unidad

    def _extraer_modificadores(
        self, clausula_norm: str, span_producto: Optional[Tuple[int, int]]
    ) -> Tuple[List[str], List[str]]:
        exclusiones: List[str] = []
        adiciones: List[str] = []
        # Analizar modificadores principalmente a la derecha del producto para no confundir "doble porcion"
        zona = clausula_norm[span_producto[1] :].strip() if span_producto else clausula_norm
        if not zona:
            return exclusiones, adiciones

        ingredientes = sorted(
            [normalizar_texto(i) for i in self.ontologia.get("ingredientes_modificables", [])],
            key=len,
            reverse=True,
        )
        marc_excl = sorted(
            [normalizar_texto(m) for m in self.ontologia.get("marcadores_exclusion", [])],
            key=len,
            reverse=True,
        )
        marc_adic = sorted(
            [normalizar_texto(m) for m in self.ontologia.get("marcadores_adicion", [])],
            key=len,
            reverse=True,
        )

        # Exclusiones (con soporte de Levenshtein para ingredientes mal escritos como "sebolla")
        for m in marc_excl:
            for patron in re.finditer(r"\b" + re.escape(m) + r"\s+([a-z]+(?:\s+[a-z]+)?)", zona):
                cand = patron.group(1).strip()
                encontrado = None
                for ing in ingredientes:
                    if cand.startswith(ing):
                        encontrado = ing
                        break
                if not encontrado:
                    primera = cand.split()[0]
                    for ing in ingredientes:
                        if " " not in ing and len(primera) >= 4 and distancia_levenshtein(primera, ing) <= 2:
                            encontrado = ing
                            break
                if encontrado and encontrado not in exclusiones:
                    exclusiones.append(encontrado)

        # Adiciones
        for m in marc_adic:
            for patron in re.finditer(r"\b" + re.escape(m) + r"\s+([a-z]+(?:\s+[a-z]+)?)", zona):
                cand = patron.group(1).strip()
                for ing in ingredientes:
                    if cand.startswith(ing) and ing not in exclusiones and ing not in adiciones:
                        adiciones.append(ing)
                        break

        return exclusiones, adiciones

    def entrenar(
        self,
        mensajes: List[Dict[str, Any]],
        callback: Optional[Callable[[str, str, float, Optional[Dict[str, Any]]], None]] = None,
    ) -> Dict[str, Any]:
        """Entrena el modelo DBSCAN de forma no supervisada y calcula métricas."""
        t0 = time.perf_counter()

        def reportar(etapa: str, mensaje: str, pct: float, extra: Optional[Dict[str, Any]] = None):
            if callback:
                callback(etapa, mensaje, pct, extra)

        reportar("segmentacion", f"Segmentando {len(mensajes)} mensajes sin etiquetas en cláusulas...", 10.0)
        clausulas: List[str] = []
        for m in mensajes:
            clausulas.extend(segmentar_en_clausulas(m.get("texto", "")))

        self.corpus_clausulas = clausulas
        reportar(
            "tfidf",
            f"Vectorizando {len(clausulas)} cláusulas con TF-IDF (n-gramas 1..{self.ngram_max})...",
            24.0,
        )

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, self.ngram_max),
            sublinear_tf=True,
            min_df=2,
        )
        X = self.vectorizer.fit_transform(clausulas)
        self.corpus_vectores = X

        # Curva k-distance (distancia coseno al k-ésimo vecino más cercano)
        reportar("kdist", f"Calculando distancias coseno y curva k-distance (k={self.min_samples})...", 38.0)
        k_vecinos = min(self.min_samples, max(2, X.shape[0] - 1))
        nn = NearestNeighbors(n_neighbors=k_vecinos, metric="cosine")
        nn.fit(X)
        distancias, _ = nn.kneighbors(X)
        k_dists = np.sort(distancias[:, -1])

        # Muestrear ~80 puntos para la gráfica SVG
        indices_muestra = np.linspace(0, len(k_dists) - 1, min(80, len(k_dists)), dtype=int)
        k_distance_curve = [
            {"idx": int(i), "dist": round(float(k_dists[i]), 4)}
            for i in indices_muestra
        ]

        # Barrido de sensibilidad de eps (para curvas de entrenamiento y métricas)
        reportar("sweep", "Ejecutando barrido de sensibilidad del radio eps...", 52.0)
        eps_candidatos = sorted(
            set(
                [round(v, 2) for v in np.linspace(0.15, 0.75, 9)]
                + [round(self.eps, 2)]
            )
        )
        eps_sweep: List[Dict[str, Any]] = []
        svd_eval = TruncatedSVD(n_components=min(10, max(2, X.shape[1] - 1)), random_state=42)
        X_svd_eval = svd_eval.fit_transform(X)

        for idx_e, e_val in enumerate(eps_candidatos):
            tmp = DBSCAN(eps=e_val, min_samples=self.min_samples, metric="cosine")
            lbls = tmp.fit_predict(X)
            unicos = [c for c in set(lbls) if c != -1]
            n_cl = len(unicos)
            noise_pct = float(np.mean(lbls == -1)) * 100.0
            sil = None
            mask = lbls != -1
            if n_cl >= 2 and int(np.sum(mask)) > n_cl:
                try:
                    n_valid = int(np.sum(mask))
                    sample_sz = min(2000, n_valid) if n_valid > 2000 else None
                    sil = round(
                        float(
                            silhouette_score(
                                X[mask],
                                lbls[mask],
                                metric="cosine",
                                sample_size=sample_sz,
                                random_state=42,
                            )
                        ),
                        4,
                    )
                except Exception:
                    sil = None
            punto = {
                "eps": float(e_val),
                "n_clusters": int(n_cl),
                "noise_pct": round(noise_pct, 2),
                "silhouette": sil,
                "selected": bool(abs(float(e_val) - self.eps) < 1e-6),
            }
            eps_sweep.append(punto)
            pct = 52.0 + ((idx_e + 1) / len(eps_candidatos)) * 22.0
            reportar(
                "sweep",
                f"Barrido eps={e_val:.2f} -> {n_cl} clústeres | Ruido: {noise_pct:.1f}% | Silhouette: {sil if sil is not None else 'N/A'}",
                pct,
                {"sweep_point": punto},
            )

        # Entrenamiento final con el eps elegido
        reportar("dbscan", f"Ajustando DBSCAN final (eps={self.eps}, min_samples={self.min_samples}, metric='cosine')...", 78.0)
        self.dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric="cosine")
        labels = self.dbscan.fit_predict(X)

        self.core_indices = np.asarray(self.dbscan.core_sample_indices_, dtype=int)
        self.core_vectores = X[self.core_indices] if len(self.core_indices) > 0 else None
        self.core_labels = labels[self.core_indices] if len(self.core_indices) > 0 else np.array([], dtype=int)

        core_set = set(self.core_indices.tolist())
        core_count = len(core_set)
        noise_count = int(np.sum(labels == -1))
        border_count = int(len(labels) - core_count - noise_count)

        # Densidad local por cláusula: vecinos dentro del radio eps (distancia coseno)
        nn_radius = NearestNeighbors(radius=self.eps, metric="cosine")
        nn_radius.fit(X)
        neigh_lists = nn_radius.radius_neighbors(X, return_distance=False)
        local_densities = np.array([len(lst) for lst in neigh_lists], dtype=int)

        dens_sorted = np.sort(local_densities)
        idx_dens_sample = np.linspace(0, len(dens_sorted) - 1, min(80, len(dens_sorted)), dtype=int)
        density_sorted_curve = [
            {"idx": int(i), "density": int(dens_sorted[i])}
            for i in idx_dens_sample
        ]

        # Histograma por rangos de densidad (separando Ruido/Borde vs Core >= min_samples)
        ms = self.min_samples
        rangos = [
            ("1 (Aislado)", 1, 1, "ruido"),
            (f"2–{max(2, ms - 1)} (< min)", 2, max(2, ms - 1), "borde"),
            (f"{ms}–{ms * 2}", ms, ms * 2, "core"),
            (f"{ms * 2 + 1}–{ms * 5}", ms * 2 + 1, ms * 5, "core"),
            (f"{ms * 5 + 1}–{ms * 10}", ms * 5 + 1, ms * 10, "core"),
            (f"{ms * 10 + 1}–{ms * 25}", ms * 10 + 1, ms * 25, "core"),
            (f"> {ms * 25}", ms * 25 + 1, 10**9, "core"),
        ]
        density_histogram = []
        for etiqueta_r, lo, hi, zona in rangos:
            if lo > hi:
                continue
            cnt = int(np.sum((local_densities >= lo) & (local_densities <= hi)))
            density_histogram.append(
                {
                    "label": etiqueta_r,
                    "min": int(lo),
                    "max": int(hi) if hi < 10**9 else int(np.max(local_densities)),
                    "count": cnt,
                    "pct": round((cnt / max(1, len(local_densities))) * 100.0, 2),
                    "zone": zona,
                }
            )

        density_stats = {
            "min": int(np.min(local_densities)),
            "median": round(float(np.median(local_densities)), 1),
            "mean": round(float(np.mean(local_densities)), 1),
            "p90": round(float(np.percentile(local_densities, 90)), 1),
            "max": int(np.max(local_densities)),
            "threshold_min_samples": int(self.min_samples),
        }

        # Proyección 2D con TruncatedSVD para visualizar los clústeres DBSCAN
        reportar("svd", "Calculando proyección 2D (TruncatedSVD) y perfilado automático de clústeres...", 88.0)
        self.svd = TruncatedSVD(n_components=2, random_state=42)
        coords_2d = self.svd.fit_transform(X)

        # Perfilar clústeres automáticamente (sin etiquetas manuales)
        vocab_terms = np.asarray(self.vectorizer.get_feature_names_out())
        self.cluster_profiles = {}
        unique_clusters = sorted(c for c in set(labels) if c != -1)

        for cid in unique_clusters:
            idxs = np.where(labels == cid)[0]
            sub_X = X[idxs]
            centroide = np.asarray(sub_X.mean(axis=0)).ravel()
            top_idx = centroide.argsort()[::-1][:5]
            top_terms = [str(vocab_terms[i]) for i in top_idx if centroide[i] > 0]
            ejemplos = [clausulas[i] for i in idxs[:4]]

            # Determinar automáticamente si el clúster representa un producto del menú o cortesía/relleno
            votos_producto: Dict[str, int] = {}
            for i in idxs[:60]:
                prod, score, _, _ = self._buscar_producto_en_clausula(clausulas[i])
                if prod is not None and score >= 0.72:
                    votos_producto[prod["nombre"]] = votos_producto.get(prod["nombre"], 0) + 1

            total_eval = min(len(idxs), 60)
            if votos_producto:
                prod_top, votos = max(votos_producto.items(), key=lambda kv: kv[1])
                ratio_prod = votos / max(1, total_eval)
            else:
                prod_top, ratio_prod = None, 0.0

            if prod_top and ratio_prod >= 0.45:
                rol = "producto"
                etiqueta = prod_top
            else:
                rol = "cortesia_relleno"
                etiqueta = f"Cortesía / Relleno ({', '.join(top_terms[:2])})"

            self.cluster_profiles[int(cid)] = {
                "cluster_id": int(cid),
                "size": int(len(idxs)),
                "rol": rol,
                "etiqueta": etiqueta,
                "producto_asociado": prod_top if rol == "producto" else None,
                "pureza_menu": round(ratio_prod, 3),
                "top_terms": top_terms,
                "ejemplos": ejemplos,
            }

        # Métricas no supervisadas de clustering
        mask_valid = labels != -1
        n_clusters = len(unique_clusters)
        sil_score = None
        db_index = None
        ch_index = None

        if n_clusters >= 2 and int(np.sum(mask_valid)) > n_clusters:
            try:
                n_valid = int(np.sum(mask_valid))
                sample_sz = min(2500, n_valid) if n_valid > 2500 else None
                sil_score = round(
                    float(
                        silhouette_score(
                            X[mask_valid],
                            labels[mask_valid],
                            metric="cosine",
                            sample_size=sample_sz,
                            random_state=42,
                        )
                    ),
                    4,
                )
            except Exception:
                sil_score = None
            try:
                db_index = round(float(davies_bouldin_score(X_svd_eval[mask_valid], labels[mask_valid])), 4)
            except Exception:
                db_index = None
            try:
                ch_index = round(float(calinski_harabasz_score(X_svd_eval[mask_valid], labels[mask_valid])), 2)
            except Exception:
                ch_index = None

        # Puntos para Scatter 2D (~1,200 puntos representativos) + regiones de densidad por clúster
        step = max(1, len(clausulas) // 1200)
        scatter_points = []
        for i in range(0, len(clausulas), step):
            lbl = int(labels[i])
            tipo_pto = "noise" if lbl == -1 else ("core" if i in core_set else "border")
            rol_pto = "ruido" if lbl == -1 else self.cluster_profiles[lbl]["rol"]
            etiq_pto = "Ruido (-1)" if lbl == -1 else self.cluster_profiles[lbl]["etiqueta"]
            scatter_points.append(
                {
                    "x": round(float(coords_2d[i, 0]), 4),
                    "y": round(float(coords_2d[i, 1]), 4),
                    "cluster": lbl,
                    "tipo": tipo_pto,
                    "rol": rol_pto,
                    "etiqueta": etiq_pto,
                    "density": int(local_densities[i]),
                    "texto": clausulas[i][:70],
                }
            )

        clusters_list = sorted(
            self.cluster_profiles.values(),
            key=lambda c: c["size"],
            reverse=True,
        )

        # Regiones de densidad 2D para los 16 clústeres principales descubiertos por DBSCAN
        density_cluster_regions = []
        for cprof in clusters_list[:16]:
            cid = cprof["cluster_id"]
            idxs = np.where(labels == cid)[0]
            if len(idxs) == 0:
                continue
            pts_c = coords_2d[idxs]
            cx = float(np.mean(pts_c[:, 0]))
            cy = float(np.mean(pts_c[:, 1]))
            dists_2d = np.sqrt((pts_c[:, 0] - cx) ** 2 + (pts_c[:, 1] - cy) ** 2)
            rad = float(np.percentile(dists_2d, 90)) if len(dists_2d) > 1 else 0.03
            density_cluster_regions.append(
                {
                    "cluster_id": int(cid),
                    "etiqueta": cprof["etiqueta"],
                    "rol": cprof["rol"],
                    "size": int(len(idxs)),
                    "cx": round(cx, 4),
                    "cy": round(cy, 4),
                    "radius": round(max(0.025, rad), 4),
                    "mean_density": round(float(np.mean(local_densities[idxs])), 1),
                }
            )

        # Medir reducción promedio de lectura sobre una muestra del corpus
        muestra_msgs = mensajes[: min(120, len(mensajes))]
        reducciones = []
        pedidos_detectados = 0
        for m in muestra_msgs:
            res = self.procesar_mensaje(m.get("texto", ""))
            if res["items"]:
                pedidos_detectados += 1
                reducciones.append(res["reduccion_lectura_pct"])

        avg_reduction = round(float(np.mean(reducciones)), 2) if reducciones else 0.0
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        n_prod_clusters = sum(1 for c in clusters_list if c["rol"] == "producto")
        n_cortesia_clusters = sum(1 for c in clusters_list if c["rol"] == "cortesia_relleno")

        self.metrics = {
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "train_time_ms": elapsed_ms,
            "hyperparams": {
                "eps": self.eps,
                "min_samples": self.min_samples,
                "max_features": self.max_features,
                "ngram_max": self.ngram_max,
                "metric": "cosine",
            },
            "corpus_messages": len(mensajes),
            "total_clauses": len(clausulas),
            "vocab_size": int(len(vocab_terms)),
            "menu_products": len(self._productos_planos),
            "n_clusters": n_clusters,
            "n_product_clusters": n_prod_clusters,
            "n_courtesy_clusters": n_cortesia_clusters,
            "core_points": core_count,
            "border_points": border_count,
            "noise_points": noise_count,
            "noise_pct": round((noise_count / max(1, len(clausulas))) * 100.0, 2),
            "silhouette_score": sil_score,
            "davies_bouldin_index": db_index,
            "calinski_harabasz_index": ch_index,
            "avg_text_reduction_pct": avg_reduction,
            "svd_explained_variance": round(float(np.sum(self.svd.explained_variance_ratio_)) * 100.0, 2),
            "clusters": clusters_list,
            "k_distance_curve": k_distance_curve,
            "eps_sweep": eps_sweep,
            "scatter_points": scatter_points,
            "density_stats": density_stats,
            "density_histogram": density_histogram,
            "density_sorted_curve": density_sorted_curve,
            "density_cluster_regions": density_cluster_regions,
        }

        reportar("done", f"Entrenamiento DBSCAN completado en {elapsed_ms} ms ({n_clusters} clústeres).", 100.0)
        return self.metrics

    def _asignar_cluster_nuevo(self, clausula_norm: str) -> Tuple[int, float, str]:
        """Asigna una cláusula nueva al clúster DBSCAN del punto núcleo más cercano."""
        if self.vectorizer is None or self.core_vectores is None or len(self.core_labels) == 0:
            return -1, 1.0, "ruido"

        vec = self.vectorizer.transform([clausula_norm])
        if vec.nnz == 0:
            return -1, 1.0, "ruido"

        dists = cosine_distances(vec, self.core_vectores)[0]
        idx_min = int(np.argmin(dists))
        min_dist = float(dists[idx_min])

        if min_dist <= self.eps:
            cid = int(self.core_labels[idx_min])
            tipo = "core" if min_dist <= (self.eps * 0.5) else "borde"
            return cid, round(min_dist, 4), tipo

        return -1, round(min_dist, 4), "ruido"

    def procesar_mensaje(self, texto: str) -> Dict[str, Any]:
        """Sintetiza un mensaje en una comanda rápida usando el modelo DBSCAN."""
        t0 = time.perf_counter()
        clausulas = segmentar_en_clausulas(texto)
        analisis_clausulas: List[Dict[str, Any]] = []
        items_agregados: Dict[Tuple[str, Tuple[str, ...], Tuple[str, ...]], Dict[str, Any]] = {}
        notas_atipicas: List[str] = []

        for cl in clausulas:
            cid, dist_cos, tipo_punto = self._asignar_cluster_nuevo(cl)
            perfil = self.cluster_profiles.get(cid) if cid != -1 else None
            prod, score_prod, metodo_match, span_prod = self._buscar_producto_en_clausula(cl)

            accion = "descartado_cortesia"
            rol_clausula = "cortesia_relleno"
            etiqueta_cluster = perfil["etiqueta"] if perfil else "Ruido / Atípico (-1)"

            if prod is not None and score_prod >= 0.72:
                cantidad, unidad = self._extraer_cantidad_y_unidad(cl, span_prod)
                exclusiones, adiciones = self._extraer_modificadores(cl, span_prod)
                clave = (prod["nombre"], unidad or "", tuple(sorted(exclusiones)), tuple(sorted(adiciones)))
                if clave in items_agregados:
                    items_agregados[clave]["cantidad"] += cantidad
                else:
                    items_agregados[clave] = {
                        "producto_normalizado": prod["nombre"],
                        "categoria": prod["categoria"],
                        "cantidad": cantidad,
                        "unidad": unidad,
                        "exclusiones": exclusiones,
                        "adiciones": adiciones,
                        "precio_unitario": prod["precio"],
                        "metodo_match": metodo_match,
                        "cluster_dbscan": cid,
                    }
                accion = "retenido_pedido"
                rol_clausula = "producto"
            elif cid == -1:
                # Ruido DBSCAN sin producto: puede ser una nota especial o consulta
                rol_clausula = "ruido"
                accion = "nota_atipica"
                if len(cl.split()) >= 3:
                    notas_atipicas.append(cl)
            else:
                rol_clausula = perfil["rol"] if perfil else "cortesia_relleno"
                accion = "descartado_cortesia"

            analisis_clausulas.append(
                {
                    "clausula": cl,
                    "cluster_id": cid,
                    "etiqueta_cluster": etiqueta_cluster,
                    "tipo_punto": tipo_punto,
                    "distancia_coseno": dist_cos,
                    "rol": rol_clausula,
                    "accion": accion,
                    "producto_detectado": prod["nombre"] if prod else None,
                    "metodo_match": metodo_match,
                }
            )

        items = list(items_agregados.values())
        partes_comanda = []
        total_estimado = 0.0
        for it in items:
            linea = f"{it['cantidad']}x"
            if it.get("unidad"):
                linea += f" ({it['unidad']})"
            linea += f" {it['producto_normalizado']}"
            detalles = []
            if it["exclusiones"]:
                detalles.append("sin " + ", ".join(it["exclusiones"]))
            if it["adiciones"]:
                detalles.append("con " + ", ".join(it["adiciones"]))
            if detalles:
                linea += f" ({'; '.join(detalles)})"
            partes_comanda.append(linea)
            total_estimado += it["cantidad"] * float(it["precio_unitario"])

        if partes_comanda:
            comanda = ", ".join(partes_comanda)
            tipo_mensaje = "pedido"
        elif notas_atipicas:
            comanda = "SIN ÍTEMS DE MENÚ · Mensaje atípico / consulta (Ruido DBSCAN)"
            tipo_mensaje = "consulta_o_ruido"
        else:
            comanda = "SIN PEDIDO · Solo cortesía o saludo (Filtrado por DBSCAN)"
            tipo_mensaje = "cortesia"

        orig_len = max(1, len(texto.strip()))
        comp_len = len(comanda) if partes_comanda else 0
        reduccion_pct = round(max(0.0, ((orig_len - comp_len) / orig_len) * 100.0), 1)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        contrato_json = {
            "tipo_detectado": tipo_mensaje,
            "modelo": "DBSCAN (metric=cosine)",
            "items": [
                {
                    "cantidad": it["cantidad"],
                    "unidad": it.get("unidad"),
                    "producto": it["producto_normalizado"],
                    "exclusiones": it["exclusiones"],
                    "adiciones": it["adiciones"],
                    "subtotal": round(it["cantidad"] * float(it["precio_unitario"]), 2),
                }
                for it in items
            ],
            "notas_atipicas_ruido": notas_atipicas,
            "total_estimado": round(total_estimado, 2),
        }

        return {
            "ok": True,
            "texto_original": texto,
            "tipo_detectado": tipo_mensaje,
            "comanda_cocina": comanda,
            "reduccion_lectura_pct": reduccion_pct,
            "latency_ms": latency_ms,
            "items": items,
            "clausulas": analisis_clausulas,
            "contrato_json": contrato_json,
        }

    def guardar(self, ruta_modelo: str, ruta_metricas: str) -> None:
        os.makedirs(os.path.dirname(ruta_modelo), exist_ok=True)
        os.makedirs(os.path.dirname(ruta_metricas), exist_ok=True)
        joblib.dump(self, ruta_modelo)
        with open(ruta_metricas, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, ensure_ascii=False, indent=2)

    @classmethod
    def cargar(cls, ruta_modelo: str) -> "SintetizadorPedidosDBSCAN":
        return joblib.load(ruta_modelo)

    def generar_graficas_png(self, ruta_png: str) -> str:
        """Genera un panel 2x3 de gráficas con matplotlib (incluye densidad) y lo guarda como PNG."""
        os.makedirs(os.path.dirname(ruta_png), exist_ok=True)
        fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), facecolor="#f6f2ea")
        fig.suptitle(
            f"Evaluación Modelo No Supervisado DBSCAN (eps={self.eps}, min_samples={self.min_samples}, cosine)",
            fontsize=13,
            fontweight="bold",
            color="#1e1a17",
        )

        # 1. Proyección 2D de clústeres DBSCAN
        ax = axes[0, 0]
        ax.set_facecolor("#fffdf9")
        pts = self.metrics.get("scatter_points", [])
        xs_noise = [p["x"] for p in pts if p["cluster"] == -1]
        ys_noise = [p["y"] for p in pts if p["cluster"] == -1]
        xs_prod = [p["x"] for p in pts if p["cluster"] != -1 and p["rol"] == "producto"]
        ys_prod = [p["y"] for p in pts if p["cluster"] != -1 and p["rol"] == "producto"]
        xs_cort = [p["x"] for p in pts if p["cluster"] != -1 and p["rol"] != "producto"]
        ys_cort = [p["y"] for p in pts if p["cluster"] != -1 and p["rol"] != "producto"]

        ax.scatter(xs_noise, ys_noise, c="#9b2626", marker="x", s=24, alpha=0.6, label="Ruido (-1)")
        ax.scatter(xs_cort, ys_cort, c="#264d7a", s=22, alpha=0.75, label="Clústeres Cortesía")
        ax.scatter(xs_prod, ys_prod, c="#2b6b3e", s=26, alpha=0.8, label="Clústeres Producto")
        ax.set_title("Proyección 2D (TruncatedSVD) · Clústeres DBSCAN", fontsize=10, fontweight="bold")
        ax.set_xlabel("Componente 1")
        ax.set_ylabel("Componente 2")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.25)

        # 2. Gráfica de Agrupaciones de Puntos por Densidad (coloreado por cada clúster DBSCAN)
        ax = axes[0, 1]
        ax.set_facecolor("#fffdf9")
        paleta = [
            "#c84b31", "#2b6b3e", "#264d7a", "#9c5d0f", "#6d3b6e", "#18848a",
            "#d97706", "#059669", "#4f46e5", "#be185d", "#0284c7", "#65a30d",
        ]
        regiones = self.metrics.get("density_cluster_regions", [])
        top_cids = [r["cluster_id"] for r in regiones[:12]]
        cid_to_color = {cid: paleta[idx % len(paleta)] for idx, cid in enumerate(top_cids)}

        # Ruido (-1) en fondo con 'x' gris/roja
        ax.scatter(
            [p["x"] for p in pts if p["cluster"] == -1],
            [p["y"] for p in pts if p["cluster"] == -1],
            c="#b8aba0", marker="x", s=16, alpha=0.55, label="Ruido (-1)",
        )
        # Otros clústeres menores
        ax.scatter(
            [p["x"] for p in pts if p["cluster"] != -1 and p["cluster"] not in cid_to_color],
            [p["y"] for p in pts if p["cluster"] != -1 and p["cluster"] not in cid_to_color],
            c="#78716c", s=14, alpha=0.45, label="Otros clústeres",
        )
        # Top clústeres por densidad con halo y puntos Core/Borde
        for idx_r, reg in enumerate(regiones[:12]):
            cid = reg["cluster_id"]
            col = cid_to_color[cid]
            halo = plt.Circle((reg["cx"], reg["cy"]), reg["radius"], color=col, alpha=0.10, zorder=1)
            borde = plt.Circle((reg["cx"], reg["cy"]), reg["radius"], color=col, fill=False, linestyle="--", linewidth=0.9, alpha=0.5, zorder=2)
            ax.add_patch(halo)
            ax.add_patch(borde)
            sub_pts = [p for p in pts if p["cluster"] == cid]
            lbl_short = f"C{cid}: {reg['etiqueta'][:14]}" if idx_r < 6 else None
            ax.scatter(
                [p["x"] for p in sub_pts],
                [p["y"] for p in sub_pts],
                c=col, s=24, alpha=0.88, edgecolors="#ffffff", linewidths=0.35, label=lbl_short, zorder=3,
            )
        ax.set_title("Agrupaciones por Densidad DBSCAN (Clústeres + Halos)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Componente 1")
        ax.set_ylabel("Componente 2")
        ax.legend(fontsize=7, loc="best", ncol=2)
        ax.grid(alpha=0.25)

        # 3. Curva k-Distance (codo para elegir eps)
        ax = axes[0, 2]
        ax.set_facecolor("#fffdf9")
        kd = self.metrics.get("k_distance_curve", [])
        if kd:
            ax.plot([p["idx"] for p in kd], [p["dist"] for p in kd], color="#c84b31", linewidth=2)
            ax.axhline(self.eps, color="#2b6b3e", linestyle="--", linewidth=1.5, label=f"eps actual = {self.eps}")
        ax.set_title(f"Curva k-Distance (k={self.min_samples}, Distancia Coseno)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Cláusulas ordenadas")
        ax.set_ylabel("Distancia coseno al k-ésimo vecino")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        # 4. Sensibilidad de eps: Silhouette Score y % Ruido
        ax = axes[1, 0]
        ax.set_facecolor("#fffdf9")
        sw = self.metrics.get("eps_sweep", [])
        if sw:
            eps_vals = [p["eps"] for p in sw]
            sils = [p["silhouette"] if p["silhouette"] is not None else 0.0 for p in sw]
            noises = [p["noise_pct"] / 100.0 for p in sw]
            ax.plot(eps_vals, sils, marker="o", color="#2b6b3e", linewidth=2, label="Silhouette Score")
            ax.plot(eps_vals, noises, marker="s", color="#9b2626", linewidth=1.8, linestyle="--", label="Proporción Ruido (-1)")
            ax.axvline(self.eps, color="#c84b31", linestyle=":", linewidth=1.5)
        ax.set_title("Sensibilidad al Parámetro eps (Silhouette vs. Ruido)", fontsize=10, fontweight="bold")
        ax.set_xlabel("eps (radio de vecindad coseno)")
        ax.set_ylabel("Score / Proporción")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        # 5. Perfil de Densidad Ordenada (vs umbral min_samples)
        ax = axes[1, 1]
        ax.set_facecolor("#fffdf9")
        dc = self.metrics.get("density_sorted_curve", [])
        if dc:
            xs_d = [p["idx"] for p in dc]
            ys_d = [p["density"] for p in dc]
            ax.fill_between(xs_d, ys_d, color="#2b6b3e", alpha=0.22)
            ax.plot(xs_d, ys_d, color="#2b6b3e", linewidth=2, label="Vecinos en radio eps")
            ax.axhline(self.min_samples, color="#c84b31", linestyle="--", linewidth=1.6, label=f"min_samples = {self.min_samples}")
            ax.set_yscale("symlog", linthresh=10)
        ax.set_title("Curva de Densidad Ordenada (Core vs. Ruido)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Cláusulas ordenadas por densidad")
        ax.set_ylabel("Vecinos dentro de eps (escala log)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        # 6. Top clústeres por tamaño
        ax = axes[1, 2]
        ax.set_facecolor("#fffdf9")
        top_cl = self.metrics.get("clusters", [])[:10]
        if top_cl:
            nombres = [f"C{c['cluster_id']}: {c['etiqueta'][:22]}" for c in top_cl][::-1]
            tamanos = [c["size"] for c in top_cl][::-1]
            colores = ["#2b6b3e" if c["rol"] == "producto" else "#264d7a" for c in top_cl][::-1]
            ax.barh(nombres, tamanos, color=colores)
        ax.set_title("Top 10 Clústeres Descubiertos (Verde=Producto, Azul=Cortesía)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Cantidad de cláusulas")
        ax.grid(axis="x", alpha=0.25)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(ruta_png, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        return ruta_png
