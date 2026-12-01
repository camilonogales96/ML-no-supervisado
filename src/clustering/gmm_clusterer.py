"""
FASE 5B · Clustering Probabilístico: Gaussian Mixture Models (GMM)
Ajuste mediante Expectación-Maximización (EM) y selección de k por BIC/AIC.
Proporciona asignación suave (probabilidades posteriores por clúster).
"""

from typing import Dict, List, Any
import numpy as np
from sklearn.mixture import GaussianMixture


def fit_gmm(
    X: np.ndarray,
    n_components: int,
    covariance_type: str = "full",
    n_init: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        n_init=n_init,
        reg_covar=1e-5,
        random_state=random_state,
    )
    labels = gmm.fit_predict(X).astype(np.int32)
    probs = gmm.predict_proba(X).astype(np.float32)
    return {
        "n_components": n_components,
        "labels": labels,
        "probs": probs,
        "bic": round(float(gmm.bic(X)), 2),
        "aic": round(float(gmm.aic(X)), 2),
        "converged": bool(gmm.converged_),
    }


def sweep_gmm_k(
    X: np.ndarray,
    k_values: List[int] = list(range(2, 13)),
    covariance_type: str = "full",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Realiza barrido de k para seleccionar componentes óptimos por BIC mínimo."""
    runs = []
    for k in k_values:
        res = fit_gmm(X, n_components=k, covariance_type=covariance_type, random_state=random_state)
        runs.append(res)
    best = min(runs, key=lambda r: r["bic"])
    return {"best": best, "runs": runs}
