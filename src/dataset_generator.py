"""Generador de corpus no etiquetado de pedidos de restaurante en español.

Produce mensajes realistas (pedidos amables largos, pedidos cortos, saludos,
despedidas, consultas y frases con regionalismos o errores de tipeo) para
entrenar el modelo no supervisado DBSCAN sin usar etiquetas de clase.
"""

import json
import os
import random
from typing import Dict, List


SALUDOS = [
    "Hola buenas tardes",
    "Hola buenas noches",
    "Buen día",
    "Buenas tardes, disculpe la molestia",
    "Hola amigo, ¿cómo estás?",
    "Buenas noches, espero que estén bien",
    "Qué tal, buenas tardes",
    "Hola, disculpa que te moleste",
    "Buenas, una consulta rápida",
    "Hola, por favor",
]

INTENCIONES_PEDIDO = [
    "quisiera pedir",
    "me gustaría pedir",
    "quiero pedir si todavía atienden",
    "por favor me puedes preparar",
    "me mandas por favor",
    "quisiera ordenar",
    "necesito pedir para llevar",
    "me regalas por favor",
    "ponme por favor",
    "te hago un pedido",
]

DESPEDIDAS = [
    "muchas gracias por su atención",
    "muchas gracias",
    "por favor, gracias",
    "gracias de antemano",
    "porfa gracias",
    "mil gracias",
    "quedo atento, gracias",
    "te agradezco mucho",
    "gracias, buen servicio",
    "por favor y gracias",
]

CONSULTAS_Y_OTROS = [
    "¿A qué hora cierran hoy?",
    "¿Aceptan pago con tarjeta o QR al entregar?",
    "¿Hacen entregas a domicilio por esta zona?",
    "¿Cuánto demora el envío aproximadamente?",
    "¿Tienen menú vegetariano hoy?",
    "Hola, solo quería saber si ya abrieron",
    "¿Cuál es el costo del delivery?",
    "¿Puedo pagar en efectivo cuando llegue?",
    "Mi pedido anterior llegó muy rico, felicitaciones",
    "¿Tienen promociones vigentes esta noche?",
]

FRASES_ATIPICAS_RUIDO = [
    "hoy es el cumpleaños de mi mamá, si pueden pongan una velita",
    "tocar el timbre azul del segundo piso porque el perro ladra fuerte",
    "soy alérgico al maní así que cuiden la contaminación cruzada",
    "si el repartidor se pierde que llame al número alternativo",
    "necesito factura a nombre de Comercial Andes NIT 445566",
    "empaquen todo separado porque es para tres personas distintas",
    "sin cubiertos descartables por favor, cuidemos el medio ambiente",
    "manden varias servilletas extra que estamos en la oficina",
]

EXCLUSIONES_COMUNES = [
    "sin cebolla",
    "sin tomate",
    "sin mayonesa",
    "sin pepinillos",
    "nada de picante",
    "cero cebolla",
    "sin sal",
    "sin hielo",
]

ADICIONES_COMUNES = [
    "con extra queso",
    "con tocino",
    "con salsa barbacoa",
    "con doble queso",
]

CANTIDADES = ["1", "2", "3", "una", "un", "dos", "tres"]


def _inyectar_error_tipeo(texto: str, rng: random.Random) -> str:
    reemplazos = [
        ("hamburguesa", "hamburgesa"),
        ("cerveza", "cervesa"),
        ("cebolla", "sebolla"),
        ("papas", "pappas"),
        ("cheeseburger", "chesburger"),
    ]
    for orig, typo in reemplazos:
        if orig in texto.lower() and rng.random() < 0.25:
            return texto.replace(orig, typo, 1)
    return texto


def generar_corpus(
    ruta_ontologia: str,
    ruta_salida: str,
    cantidad_mensajes: int = 420,
    semilla: int = 42,
) -> List[Dict]:
    """Genera y guarda un corpus de mensajes sin etiquetas de entrenamiento."""
    rng = random.Random(semilla)
    with open(ruta_ontologia, "r", encoding="utf-8") as f:
        ontologia = json.load(f)

    productos_por_cat = ontologia["categorias"]
    hamburguesas = productos_por_cat["hamburguesas"]
    acompanamientos = productos_por_cat["acompanamientos"]
    bebidas = productos_por_cat["bebidas"]
    todos_productos = hamburguesas + acompanamientos + bebidas

    mensajes: List[Dict] = []

    for idx in range(1, cantidad_mensajes + 1):
        tipo = rng.choices(
            ["pedido_largo", "pedido_medio", "pedido_corto", "consulta", "saludo"],
            weights=[0.38, 0.30, 0.16, 0.10, 0.06],
            k=1,
        )[0]

        if tipo == "consulta":
            saludo = rng.choice(SALUDOS) if rng.random() < 0.6 else ""
            consulta = rng.choice(CONSULTAS_Y_OTROS)
            desp = rng.choice(DESPEDIDAS) if rng.random() < 0.4 else ""
            partes = [p for p in [saludo, consulta, desp] if p]
            texto = ", ".join(partes)
        elif tipo == "saludo":
            texto = f"{rng.choice(SALUDOS)}, {rng.choice(DESPEDIDAS)}"
        else:
            n_items = 2 if tipo in ("pedido_largo", "pedido_medio") else 1
            if tipo == "pedido_largo" and rng.random() < 0.35:
                n_items = 3

            elegidos = []
            if n_items == 1:
                elegidos = [rng.choice(todos_productos)]
            elif n_items == 2:
                elegidos = [rng.choice(hamburguesas), rng.choice(acompanamientos + bebidas)]
            else:
                elegidos = [
                    rng.choice(hamburguesas),
                    rng.choice(acompanamientos),
                    rng.choice(bebidas),
                ]

            clausulas_items = []
            for prod in elegidos:
                cant = rng.choice(CANTIDADES)
                alias = rng.choice(prod["sinonimos"])
                frag = f"{cant} {alias}"
                if prod in hamburguesas and rng.random() < 0.45:
                    frag += f" {rng.choice(EXCLUSIONES_COMUNES[:6])}"
                elif prod in hamburguesas and rng.random() < 0.25:
                    frag += f" {rng.choice(ADICIONES_COMUNES)}"
                elif prod in acompanamientos and rng.random() < 0.20:
                    frag += " sin sal"
                elif prod in bebidas and rng.random() < 0.20:
                    frag += " sin hielo"
                clausulas_items.append(frag)

            if rng.random() < 0.12:
                clausulas_items[0] = _inyectar_error_tipeo(clausulas_items[0], rng)

            bloque_items = " y ".join(clausulas_items)
            if len(clausulas_items) == 3:
                bloque_items = f"{clausulas_items[0]}, {clausulas_items[1]} y {clausulas_items[2]}"

            if tipo == "pedido_largo":
                nota_ruido = f", {rng.choice(FRASES_ATIPICAS_RUIDO)}" if rng.random() < 0.18 else ""
                texto = (
                    f"{rng.choice(SALUDOS)}, {rng.choice(INTENCIONES_PEDIDO)} "
                    f"{bloque_items}{nota_ruido}, {rng.choice(DESPEDIDAS)}"
                )
            elif tipo == "pedido_medio":
                texto = f"{rng.choice(SALUDOS)}, {rng.choice(INTENCIONES_PEDIDO)} {bloque_items}, gracias"
            else:
                texto = f"{rng.choice(INTENCIONES_PEDIDO)} {bloque_items}"

        mensajes.append(
            {
                "id": f"msg_{idx:04d}",
                "texto": texto,
            }
        )

    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(mensajes, f, ensure_ascii=False, indent=2)

    return mensajes


if __name__ == "__main__":
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ont = os.path.join(raiz, "data", "raw", "menu_ontology.json")
    out = os.path.join(raiz, "data", "raw", "pedidos_corpus.json")
    datos = generar_corpus(ont, out)
    print(f"Corpus no etiquetado generado: {len(datos)} mensajes en {out}")
