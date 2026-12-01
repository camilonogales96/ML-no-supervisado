"""
FASE 2 · Preparación del Corpus No Supervisado e Inyección de Outliers
- Unifica textos libres desde data/raw/ (train.json, val.json, test.json, dataset_pedidos_lote1.csv).
- Deduplica textos exactos para evitar picos artificiales de densidad.
- Inyecta pedidos atípicos (outliers) controlados: ambiguos, cancelaciones, fuera de menú y ruido.
- Separa estrictamente los textos (entrada al pipeline) de la metadata de auditoría post-hoc.
"""

import os
import sys
import json
import random
import pandas as pd
from typing import List, Dict, Any, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.text_cleaner import tokenize_and_clean


def build_outliers(seed: int = 42) -> List[Tuple[str, str]]:
    """
    Genera ~100 casos atípicos únicos para evaluar la detección de anomalías (LOF)
    y la robustez de los algoritmos de clustering.
    """
    rng = random.Random(seed)

    ambiguos_base = [
        "Lo de siempre, por favor",
        "Igual que mi pedido de ayer, gracias",
        "Mándame lo mismo de la última vez",
        "Dame algo rápido para almorzar, lo que recomiendes",
        "Sorpréndeme con el combo del chef",
        "Cualquier cosa que esté lista ya, tengo prisa",
        "Lo que pido todos los viernes por la noche",
        "Un menú cualquiera pero que llene bastante",
        "¿Me repites la orden del sábado pasado?",
        "Algo liviano para cenar hoy, tú decide",
    ]

    cancelaciones_base = [
        "Quiero cancelar mi pedido anterior",
        "Por favor anulen la orden que acabo de enviar",
        "Disculpe, ya no voy a querer el pedido, cancelen todo",
        "Necesito suspender la entrega porque me equivoqué de dirección",
        "Cancelen mi compra, acabo de resolver por otro lado",
        "¿Puedo anular el pedido recién hecho antes de que salga?",
        "Me arrepentí, no preparen nada por favor",
        "Cancela la orden número 45 urgente",
    ]

    fuera_menu_base = [
        "Me gustaría 1 pizza sin cebolla y nada de picante, por favor",
        "Quisiera pedir 2 pizzas pepperoni familiares con borde de queso",
        "Hola, ¿me mandan 3 tacos al pastor con cilantro y limón?",
        "Buenas noches, quisiera 1 lasaña boloñesa con pan de ajo",
        "Por favor 2 rollos de sushi acevichado sin queso crema",
        "Me da 1 ensalada césar con pollo a la plancha sin crutones",
        "Quisiera 2 empanadas de carne picante y 1 humita al horno",
        "Hola buenas, 1 ceviche mixto con camote y cancha sin apio",
        "Para llevar 2 burritos de frijoles con guacamole extra",
        "¿Tendrán sopa ramen de cerdo sin huevo y con extra alga?",
        "Me envía 1 milanesa napolitana con puré de papa",
        "Quiero 1 arroz chaufa especial sin sillao por favor",
    ]

    ruido_admin_base = [
        "Solo necesito factura electrónica con mi NIT de ayer",
        "Hola, estoy afuera del local esperando hace 10 minutos",
        "¿Me pasan el número del repartidor por favor?",
        "Soy alérgico severo al gluten y al maní, cuidado con contaminación cruzada",
        "Por favor envíen cubiertos desechables, servilletas y factura",
        "¿Tienen espacio para reservar mesa para 8 personas esta noche?",
        "test prueba 123 ignorar mensaje",
        "Necesito que toquen el timbre del piso 4 departamento B",
        "Pueden darme cambio de un billete grande al repartidor",
        "Mi tarjeta fue rechazada en la app, ¿pago en efectivo?",
    ]

    prefijos = ["", "Hola, ", "Buenas tardes, ", "Disculpe, ", "Oiga, "]
    sufijos = ["", " por favor", " gracias", " urgente", " porfa"]

    outliers: List[Tuple[str, str]] = []
    seen = set()

    grupos = [
        ("outlier_ambiguo", ambiguos_base, 25),
        ("outlier_cancelacion", cancelaciones_base, 25),
        ("outlier_fuera_menu", fuera_menu_base, 30),
        ("outlier_ruido_admin", ruido_admin_base, 20),
    ]

    for categoria, frases, objetivo in grupos:
        # Incluir primero las frases exactas
        for frase in frases:
            if frase not in seen and len([x for x in outliers if x[1] == categoria]) < objetivo:
                seen.add(frase)
                outliers.append((frase, categoria))
        # Generar variantes únicas hasta completar el objetivo
        intentos = 0
        while len([x for x in outliers if x[1] == categoria]) < objetivo and intentos < 500:
            intentos += 1
            base = rng.choice(frases)
            pre = rng.choice(prefijos)
            suf = rng.choice(sufijos)
            cand = f"{pre}{base[0].lower() + base[1:] if pre else base}{suf}".strip()
            cand = " ".join(cand.split())
            if cand not in seen:
                seen.add(cand)
                outliers.append((cand, categoria))

    return outliers


def load_raw_records(raw_dir: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Carga los registros desde JSON y lote1 CSV preservando texto y metadata oculta."""
    all_records: List[Dict[str, Any]] = []
    seen_texts = set()

    # 1. Cargar lote1 (semilla real/multi-dialecto) primero para priorizarla
    lote1_path = os.path.join(raw_dir, "dataset_pedidos_lote1.csv")
    if os.path.exists(lote1_path):
        df_lote = pd.read_csv(lote1_path)
        for _, row in df_lote.iterrows():
            txt = str(row["texto"]).strip()
            norm_key = txt.lower()
            if norm_key in seen_texts:
                continue
            seen_texts.add(norm_key)
            n_items = 0
            if pd.notna(row.get("contrato")):
                try:
                    c = json.loads(row["contrato"])
                    n_items = len(c.get("items", []))
                except Exception:
                    pass
            all_records.append({
                "texto": txt,
                "audit_intencion": str(row["intencion"]).strip().lower(),
                "audit_source": "lote1_seed",
                "audit_dialecto": str(row.get("dialecto", "neutro")),
                "audit_num_items": n_items,
            })

    # 2. Cargar train.json, val.json, test.json
    for fname in ["train.json", "val.json", "test.json"]:
        fpath = os.path.join(raw_dir, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            txt = str(item["texto"]).strip()
            norm_key = txt.lower()
            if norm_key in seen_texts:
                continue
            seen_texts.add(norm_key)
            contrato = item.get("contrato_json", {})
            n_items = len(contrato.get("items", [])) if isinstance(contrato, dict) else 0
            all_records.append({
                "texto": txt,
                "audit_intencion": str(item.get("intencion", "pedido")).strip().lower(),
                "audit_source": f"raw_{fname.replace('.json', '')}",
                "audit_dialecto": str(item.get("dialecto", "neutro")),
                "audit_num_items": n_items,
            })

    # 3. Separar pedidos puros vs corpus completo deduplicado
    pedidos_only = [r for r in all_records if r["audit_intencion"] == "pedido"]
    return pedidos_only, all_records


def prepare_and_save(raw_dir: str, processed_dir: str) -> None:
    os.makedirs(processed_dir, exist_ok=True)
    pedidos_only, all_dedup = load_raw_records(raw_dir)
    outliers = build_outliers(seed=42)

    def _assemble_and_export(records: List[Dict[str, Any]], out_name: str, audit_name: str) -> None:
        combined = list(records)
        existing_lower = {r["texto"].lower() for r in combined}
        for out_txt, out_cat in outliers:
            if out_txt.lower() not in existing_lower:
                existing_lower.add(out_txt.lower())
                combined.append({
                    "texto": out_txt,
                    "audit_intencion": "outlier",
                    "audit_source": out_cat,
                    "audit_dialecto": "mixto",
                    "audit_num_items": 0,
                })

        rng = random.Random(42)
        rng.shuffle(combined)

        corpus_rows = []
        audit_rows = []
        for idx, rec in enumerate(combined):
            doc_id = f"doc_{idx:04d}"
            toks_base = tokenize_and_clean(rec["texto"], remove_stopwords=False)
            toks_nostop = tokenize_and_clean(rec["texto"], remove_stopwords=True)
            corpus_rows.append({
                "doc_id": doc_id,
                "texto": rec["texto"],
                "tokens_base": json.dumps(toks_base, ensure_ascii=False),
                "tokens_nostop": json.dumps(toks_nostop, ensure_ascii=False),
                "n_tokens_base": len(toks_base),
                "n_tokens_nostop": len(toks_nostop),
            })
            audit_rows.append({
                "doc_id": doc_id,
                "audit_intencion": rec["audit_intencion"],
                "audit_source": rec["audit_source"],
                "audit_dialecto": rec["audit_dialecto"],
                "audit_num_items": rec["audit_num_items"],
            })

        pd.DataFrame(corpus_rows).to_csv(os.path.join(processed_dir, out_name), index=False, encoding="utf-8")
        pd.DataFrame(audit_rows).to_csv(os.path.join(processed_dir, audit_name), index=False, encoding="utf-8")
        print(f"Exportado {out_name}: {len(corpus_rows)} documentos | auditoría -> {audit_name}")

    _assemble_and_export(pedidos_only, "corpus_pedidos.csv", "audit_pedidos.csv")
    _assemble_and_export(all_dedup, "corpus_completo_dedup.csv", "audit_completo.csv")


if __name__ == "__main__":
    raw_path = os.path.join(PROJECT_ROOT, "data", "raw")
    processed_path = os.path.join(PROJECT_ROOT, "data", "processed")
    prepare_and_save(raw_path, processed_path)
