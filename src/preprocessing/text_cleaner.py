"""
Limpieza, normalización y tokenización por reglas para textos de pedidos en español.
Sin dependencias externas ni modelos preentrenados.
Soporta modo con y sin eliminación de stopwords del dominio para estudios de ablación.
"""

import re
import unicodedata
from typing import List, Set

TOKEN_PATTERN = re.compile(r"[a-záéíóúüñ0-9]+", re.UNICODE)

NUMBER_MAP = {
    "un": "1",
    "uno": "1",
    "una": "1",
    "dos": "2",
    "tres": "3",
    "cuatro": "4",
    "cinco": "5",
    "seis": "6",
    "siete": "7",
    "ocho": "8",
    "nueve": "9",
    "diez": "10",
}

# Stopwords de cortesía y relleno conversacional (no aportan contenido del pedido)
DOMAIN_STOPWORDS: Set[str] = {
    "hola", "buenas", "buenos", "buen", "tardes", "noches", "dias", "día",
    "disculpe", "molestia", "pregunta", "por", "favor", "favorcito", "porfa",
    "plis", "quisiera", "gustaria", "gustaría", "quiero", "pedir", "pedirme",
    "ordenar", "deseo", "voy", "a", "me", "pone", "pones", "poneme", "ponme",
    "trae", "traes", "traés", "manda", "mandame", "mándeme", "mandas", "mandás",
    "da", "das", "deme", "anotame", "anóteme", "gracias", "muchas", "mil",
    "antemano", "se", "lo", "agradeceria", "agradecería", "che", "amigo",
    "amigos", "estimado", "caserito", "oiga", "oigan", "majos", "este", "eh",
    "sale", "vale", "joya", "diez", "que", "qué", "tal", "como", "cómo", "va",
    "sirve", "preparas", "envia", "envía", "serian", "serían", "para", "y",
    "e", "el", "la", "los", "las", "de", "del", "al", "también", "tambien",
    "ademas", "además", "xfa", "porfavor", "x", "favor",
}

# Tokens protegidos que nunca deben eliminarse aunque aparezcan en otras listas
PROTECTED_TOKENS: Set[str] = {
    "sin", "nada", "cero", "no", "quitar", "quitale", "quítale", "poner",
    "pongas", "menos", "pero", "con", "doble", "triple", "extra", "mas", "más",
    "agregale", "agrégale", "adicional", "cambiando", "cambiame", "cámbiame",
    "cambiar", "vez", "porcion", "porción", "orden", "combo",
}


def strip_accents(text: str) -> str:
    """Elimina tildes preservando la letra ñ."""
    chars = []
    for ch in text:
        if ch in ("ñ", "Ñ"):
            chars.append(ch)
        else:
            decomposed = unicodedata.normalize("NFD", ch)
            chars.extend(c for c in decomposed if unicodedata.category(c) != "Mn")
    return "".join(chars)


def light_singularize(token: str) -> str:
    """Normalización morfológica ligera para variantes plurales del dominio."""
    irregular = {
        "hamburguesas": "hamburguesa",
        "dobles": "doble",
        "simples": "simple",
        "clasicas": "clasica",
        "especiales": "especial",
        "rusticas": "rustica",
        "fritas": "frita",
        "bebidas": "bebida",
        "cervezas": "cerveza",
        "latas": "lata",
        "botellas": "botella",
        "vasos": "vaso",
        "porciones": "porcion",
        "ordenes": "orden",
        "combos": "combo",
        "anillos": "anillo",
        "trocitos": "trocito",
    }
    return irregular.get(token, token)


def tokenize_and_clean(
    text: str,
    remove_stopwords: bool = False,
    normalize_numbers: bool = True,
    remove_accents: bool = True,
    apply_singularize: bool = True,
) -> List[str]:
    """
    Tokeniza y normaliza texto de pedido según parámetros configurables.
    """
    if not text:
        return []

    norm = unicodedata.normalize("NFC", text).lower().strip()
    if remove_accents:
        norm = strip_accents(norm)

    raw_tokens = TOKEN_PATTERN.findall(norm)
    cleaned: List[str] = []

    effective_stopwords = DOMAIN_STOPWORDS - PROTECTED_TOKENS
    if remove_accents:
        effective_stopwords = {strip_accents(w) for w in effective_stopwords}
        protected = {strip_accents(w) for w in PROTECTED_TOKENS}
    else:
        protected = PROTECTED_TOKENS

    for tok in raw_tokens:
        if normalize_numbers and tok in NUMBER_MAP:
            tok = NUMBER_MAP[tok]
        if apply_singularize:
            tok = light_singularize(tok)
        if remove_stopwords and tok in effective_stopwords and tok not in protected:
            continue
        cleaned.append(tok)

    return cleaned
