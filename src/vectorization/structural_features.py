"""
FASE 3 · Vectorización Opción C: Features Estructurales de la Ontología
Extrae descriptores cuantitativos orientados a la estructura del pedido
(productos, cantidades, exclusiones, modificaciones, sustituciones, cortesías y términos fuera de menú).
"""

import json
import re
from typing import List, Dict, Set, Tuple
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize

from src.preprocessing.text_cleaner import (
    DOMAIN_STOPWORDS,
    PROTECTED_TOKENS,
    strip_accents,
    light_singularize,
)


class StructuralFeatureExtractor:
    """Extrae features numéricas desde la ontología del menú sin usar etiquetas."""

    def __init__(self, ontology_path: str):
        with open(ontology_path, "r", encoding="utf-8") as f:
            self.ontology = json.load(f)

        self.cat_phrases: Dict[str, List[str]] = {}
        self.known_vocab: Set[str] = set()
        self._build_ontology_sets()
        self.scaler = StandardScaler()

        self.feature_names = [
            "n_tokens_base",
            "n_tokens_nostop",
            "ratio_cortesia",
            "n_hamburguesas",
            "n_acompanamientos",
            "n_bebidas",
            "n_productos_total",
            "n_cantidades",
            "sum_cantidades",
            "n_exclusiones",
            "n_adiciones",
            "n_sustituciones",
            "n_ingredientes",
            "ratio_fuera_ontologia",
            "has_question",
        ]

    @staticmethod
    def _clean_phrase(text: str) -> str:
        norm = strip_accents(text.lower().strip())
        toks = [light_singularize(t) for t in re.findall(r"[a-z0-9ñ]+", norm)]
        return " ".join(toks)

    def _build_ontology_sets(self) -> None:
        for cat, items in self.ontology.get("categorias", {}).items():
            phrases = []
            for item in items:
                for syn in item.get("sinonimos", []) + [item["nombre"]]:
                    cleaned = self._clean_phrase(syn)
                    if cleaned:
                        phrases.append(cleaned)
                        self.known_vocab.update(cleaned.split())
                for ing in item.get("ingredientes_base", []):
                    self.known_vocab.update(self._clean_phrase(ing).split())
            # Ordenar de más largo a más corto para matching greedy sin doble conteo
            self.cat_phrases[cat] = sorted(set(phrases), key=len, reverse=True)

        self.ingredientes = sorted(
            {self._clean_phrase(x) for x in self.ontology.get("ingredientes_modificables", [])},
            key=len,
            reverse=True,
        )
        for ing in self.ingredientes:
            self.known_vocab.update(ing.split())

        self.exclusiones_marc = sorted(
            {self._clean_phrase(x) for x in self.ontology.get("marcadores_exclusion", [])},
            key=len,
            reverse=True,
        )
        self.adiciones_marc = sorted(
            {self._clean_phrase(x) for x in self.ontology.get("marcadores_adicion", [])},
            key=len,
            reverse=True,
        )
        self.unidades = {self._clean_phrase(u) for u in self.ontology.get("unidades", [])}
        self.sustitucion_marc = ["cambiando", "cambiame", "cambiar", "en vez de"]

        self.known_vocab.update(self.unidades)
        self.known_vocab.update({strip_accents(w) for w in DOMAIN_STOPWORDS})
        self.known_vocab.update({strip_accents(w) for w in PROTECTED_TOKENS})
        for m in self.exclusiones_marc + self.adiciones_marc + self.sustitucion_marc:
            self.known_vocab.update(m.split())
        self.known_vocab.update(["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "por"])

    @staticmethod
    def _count_non_overlapping(joined_text: str, phrases: List[str]) -> int:
        count = 0
        padded = f" {joined_text} "
        for p in phrases:
            needle = f" {p} "
            if needle in padded:
                occ = padded.count(needle)
                count += occ
                padded = padded.replace(needle, " _USED_ ")
        return count

    def _extract_single(self, raw_text: str, toks_base: List[str], toks_nostop: List[str]) -> List[float]:
        n_base = len(toks_base)
        n_nostop = len(toks_nostop)
        ratio_cortesia = (n_base - n_nostop) / n_base if n_base > 0 else 0.0

        joined = " ".join(toks_base)
        n_hamb = self._count_non_overlapping(joined, self.cat_phrases.get("hamburguesas", []))
        n_acomp = self._count_non_overlapping(joined, self.cat_phrases.get("acompanamientos", []))
        n_beb = self._count_non_overlapping(joined, self.cat_phrases.get("bebidas", []))
        n_prod = n_hamb + n_acomp + n_beb

        nums = [int(t) for t in toks_nostop if t.isdigit()]
        n_cant = len(nums)
        sum_cant = sum(nums)

        n_exc = self._count_non_overlapping(joined, self.exclusiones_marc)
        n_add = self._count_non_overlapping(joined, self.adiciones_marc)
        n_sust = sum(joined.count(m) for m in self.sustitucion_marc)
        n_ing = self._count_non_overlapping(joined, self.ingredientes)

        oov_tokens = [t for t in toks_nostop if t not in self.known_vocab and not t.isdigit()]
        ratio_oov = len(oov_tokens) / n_nostop if n_nostop > 0 else 1.0

        has_q = 1.0 if "?" in raw_text else 0.0

        return [
            float(n_base),
            float(n_nostop),
            float(ratio_cortesia),
            float(n_hamb),
            float(n_acomp),
            float(n_beb),
            float(n_prod),
            float(n_cant),
            float(sum_cant),
            float(n_exc),
            float(n_add),
            float(n_sust),
            float(n_ing),
            float(ratio_oov),
            float(has_q),
        ]

    def fit_transform(
        self, raw_texts: List[str], toks_base_list: List[List[str]], toks_nostop_list: List[List[str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Retorna (matriz_cruda, matriz_escalada_L2)."""
        raw_feats = np.array(
            [self._extract_single(t, tb, tn) for t, tb, tn in zip(raw_texts, toks_base_list, toks_nostop_list)],
            dtype=np.float32,
        )
        scaled = self.scaler.fit_transform(raw_feats)
        scaled_l2 = normalize(scaled, norm="l2").astype(np.float32)
        return raw_feats, scaled_l2

    def transform(
        self, raw_texts: List[str], toks_base_list: List[List[str]], toks_nostop_list: List[List[str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transforma nuevos textos usando el scaler ya ajustado."""
        raw_feats = np.array(
            [self._extract_single(t, tb, tn) for t, tb, tn in zip(raw_texts, toks_base_list, toks_nostop_list)],
            dtype=np.float32,
        )
        scaled = self.scaler.transform(raw_feats)
        scaled_l2 = normalize(scaled, norm="l2").astype(np.float32)
        return raw_feats, scaled_l2
