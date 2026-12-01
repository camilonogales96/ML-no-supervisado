"""
DEMO INTERACTIVA · Clustering No Supervisado y Detección de Atípicos
Permite probar frases nuevas en tiempo real contra los modelos entrenados desde cero:
  - Vectorización PPMI+SVD + Features Estructurales
  - Proyección UMAP (12D) + Asignación suave GMM (probabilidades + tema del clúster)
  - Detección de pedidos atípicos con LOF (novelty=True)
  - Búsqueda de los 3 pedidos más similares del corpus por coseno

Uso:
  python demo.py
  python demo.py --text "Hola, quisiera 2 hamburguesas dobles sin cebolla"
"""

import os
import sys
import argparse
import joblib
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from src.preprocessing.text_cleaner import tokenize_and_clean
from src.vectorization.ppmi_svd import PPMISVDVectorizer
from src.vectorization.structural_features import StructuralFeatureExtractor


class UnsupervisedOrderDemo:
    def __init__(self, project_root: str = CURRENT_DIR):
        models_dir = os.path.join(project_root, "models")
        ontology_path = os.path.join(project_root, "data", "raw", "menu_ontology.json")
        bundle_path = os.path.join(models_dir, "inference_bundle.joblib")

        if not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"No existe {bundle_path}. Ejecuta primero: python src/clustering/train_inference.py"
            )

        self.ppmi_vec = PPMISVDVectorizer.load(
            os.path.join(models_dir, "vocab_nostop.json"),
            os.path.join(models_dir, "ppmi_svd_nostop.npz"),
        )
        self.struct_ext = StructuralFeatureExtractor(ontology_path)
        bundle = joblib.load(bundle_path)
        self.struct_ext.scaler = bundle["scaler"]
        self.umap_model = bundle["umap_model"]
        self.gmm_model = bundle["gmm_model"]
        self.lof_model = bundle["lof_model"]
        self.cluster_keywords = bundle["cluster_keywords"]
        self.cluster_sizes = bundle["cluster_sizes"]
        self.corpus_texts = bundle["corpus_texts"]
        self.corpus_vectors = bundle["corpus_vectors"]

    def analyze(self, text: str) -> dict:
        toks_base = tokenize_and_clean(text, remove_stopwords=False)
        toks_nostop = tokenize_and_clean(text, remove_stopwords=True)

        X_ppmi = self.ppmi_vec.transform([toks_nostop])
        raw_struct, X_struct = self.struct_ext.transform([text], [toks_base], [toks_nostop])
        X_comb = normalize(np.hstack([X_ppmi, X_struct]), norm="l2").astype(np.float32)

        # UMAP + GMM
        Z_umap = normalize(self.umap_model.transform(X_comb), norm="l2").astype(np.float32)
        probs = self.gmm_model.predict_proba(Z_umap)[0]
        top_clusters = np.argsort(-probs)
        best_c = int(top_clusters[0])

        # LOF (novelty=True)
        lof_pred = int(self.lof_model.predict(X_comb)[0])
        lof_score = float(-self.lof_model.score_samples(X_comb)[0])

        # Similitud coseno con el corpus
        sims = cosine_similarity(X_comb, self.corpus_vectors)[0]
        top_nn_idx = np.argsort(-sims)[:3]
        nearest = [
            {"texto": self.corpus_texts[int(i)], "sim_coseno": round(float(sims[i]), 4)}
            for i in top_nn_idx
        ]

        feat_dict = dict(zip(self.struct_ext.feature_names, raw_struct[0].tolist()))
        return {
            "texto": text,
            "tokens_limpios": toks_nostop,
            "estructura": {
                "productos": int(feat_dict["n_productos_total"]),
                "cantidades": int(feat_dict["n_cantidades"]),
                "exclusiones": int(feat_dict["n_exclusiones"]),
                "adiciones": int(feat_dict["n_adiciones"]),
                "sustituciones": int(feat_dict["n_sustituciones"]),
                "ratio_fuera_menu": round(feat_dict["ratio_fuera_ontologia"], 2),
            },
            "cluster_id": best_c,
            "cluster_prob": round(float(probs[best_c]) * 100.0, 2),
            "cluster_size": self.cluster_sizes.get(best_c, 0),
            "cluster_keywords": [w for w, _ in self.cluster_keywords.get(best_c, [])],
            "alt_cluster": {
                "id": int(top_clusters[1]),
                "prob": round(float(probs[top_clusters[1]]) * 100.0, 2),
                "keywords": [w for w, _ in self.cluster_keywords.get(int(top_clusters[1]), [])[:4]],
            },
            "is_outlier": lof_pred == -1,
            "lof_score": round(lof_score, 4),
            "nearest_orders": nearest,
        }


def print_result(res: dict) -> None:
    estado = "ATÍPICO / OUTLIER (LOF)" if res["is_outlier"] else "NORMAL (dentro de patrón)"
    print("\n" + "=" * 64)
    print(f"Tokens útiles       : {res['tokens_limpios']}")
    print(f"Señal estructural   : {res['estructura']}")
    print("-" * 64)
    print(f"Clúster asignado    : Clúster #{res['cluster_id']} (n={res['cluster_size']}) | Confianza: {res['cluster_prob']}%")
    print(f"Palabras clave tema : {', '.join(res['cluster_keywords'])}")
    print(f"2da opción GMM      : Clúster #{res['alt_cluster']['id']} ({res['alt_cluster']['prob']}%) -> {', '.join(res['alt_cluster']['keywords'])}")
    print(f"Detección LOF       : {estado} (score={res['lof_score']})")
    print("-" * 64)
    print("Top-3 pedidos más cercanos en el corpus (coseno):")
    for idx, item in enumerate(res["nearest_orders"], 1):
        print(f"  {idx}. [{item['sim_coseno']:.4f}] {item['texto']}")
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo en vivo de clustering no supervisado")
    parser.add_argument("--text", type=str, default=None, help="Frase única a evaluar")
    args = parser.parse_args()

    print("Cargando modelos de clustering no supervisado...")
    demo = UnsupervisedOrderDemo()
    print("Sistema listo.")

    if args.text:
        print_result(demo.analyze(args.text))
        return

    print("\nEjemplos sugeridos:")
    print('  - "Hola buenas tardes, quisiera pedir 2 hamburguesas dobles sin cebolla y papas"')
    print('  - "Poneme una simple y cambiame el tomate por lechuga porfa"')
    print('  - "Quiero cancelar mi pedido anterior"')
    print('  - "Me gustaría 1 pizza pepperoni sin cebolla"')
    print('Escribe "salir" para terminar.\n')

    while True:
        try:
            txt = input(">> Ingresa un mensaje: ").strip()
            if not txt:
                continue
            if txt.lower() in ("salir", "exit", "quit", "q"):
                break
            print_result(demo.analyze(txt))
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
