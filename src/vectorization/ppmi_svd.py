"""
FASE 3 · Vectorización Opción A: PPMI + SVD (Embeddings por co-ocurrencia)
Implementado íntegramente en NumPy, sin TF-IDF ni modelos preentrenados.
"""

import json
import math
from collections import Counter
from typing import List, Dict, Tuple, Optional
import numpy as np
from sklearn.preprocessing import normalize


class PPMISVDVectorizer:
    """
    Construye embeddings de palabras mediante matriz de co-ocurrencia,
    transformación Positive Pointwise Mutual Information (PPMI) y factorización SVD.
    El vector de cada documento es el promedio L2-normalizado de sus palabras.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        window_size: int = 4,
        min_freq: int = 1,
        svd_power: float = 0.5,
    ):
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.min_freq = min_freq
        self.svd_power = svd_power

        self.vocab: Dict[str, int] = {}
        self.id2word: Dict[int, str] = {}
        self.ppmi_matrix: Optional[np.ndarray] = None
        self.word_embeddings: Optional[np.ndarray] = None

    def fit(self, token_lists: List[List[str]]) -> "PPMISVDVectorizer":
        freqs = Counter(tok for doc in token_lists for tok in doc)
        words = sorted([w for w, c in freqs.items() if c >= self.min_freq])
        self.vocab = {w: i for i, w in enumerate(words)}
        self.id2word = {i: w for w, i in self.vocab.items()}
        v_size = len(self.vocab)

        # Matriz de co-ocurrencia ponderada por distancia 1/d
        cooc = np.zeros((v_size, v_size), dtype=np.float64)
        for doc in token_lists:
            ids = [self.vocab[w] for w in doc if w in self.vocab]
            n = len(ids)
            for i, wi in enumerate(ids):
                start = max(0, i - self.window_size)
                end = min(n, i + self.window_size + 1)
                for j in range(start, end):
                    if i == j:
                        continue
                    dist = abs(i - j)
                    cooc[wi, ids[j]] += 1.0 / dist

        total_cooc = cooc.sum()
        if total_cooc == 0:
            self.ppmi_matrix = cooc
            self.word_embeddings = np.zeros((v_size, self.embedding_dim), dtype=np.float32)
            return self

        row_sums = cooc.sum(axis=1, keepdims=True)
        col_sums = cooc.sum(axis=0, keepdims=True)

        # P(w, c) / (P(w) * P(c))
        denom = row_sums @ col_sums
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log2((cooc * total_cooc) / np.where(denom > 0, denom, 1.0))
        pmi = np.where((cooc > 0) & (denom > 0), pmi, 0.0)
        self.ppmi_matrix = np.maximum(0.0, pmi)

        # Factorización SVD truncada (Levy & Goldberg: W = U * Sigma^p)
        u, s, _ = np.linalg.svd(self.ppmi_matrix, full_matrices=False)
        k = min(self.embedding_dim, u.shape[1])
        u_k = u[:, :k]
        s_k = np.power(np.maximum(s[:k], 0.0), self.svd_power)
        emb = u_k * s_k

        # Rellenar si k < embedding_dim
        if k < self.embedding_dim:
            pad = np.zeros((v_size, self.embedding_dim - k), dtype=np.float64)
            emb = np.hstack([emb, pad])

        self.word_embeddings = normalize(emb, norm="l2").astype(np.float32)
        return self

    def transform(self, token_lists: List[List[str]]) -> np.ndarray:
        if self.word_embeddings is None:
            raise RuntimeError("Debe llamar a fit() antes de transform().")

        doc_vectors = np.zeros((len(token_lists), self.embedding_dim), dtype=np.float32)
        for i, doc in enumerate(token_lists):
            ids = [self.vocab[w] for w in doc if w in self.vocab]
            if ids:
                doc_vectors[i] = self.word_embeddings[ids].mean(axis=0)
        return normalize(doc_vectors, norm="l2").astype(np.float32)

    def fit_transform(self, token_lists: List[List[str]]) -> np.ndarray:
        return self.fit(token_lists).transform(token_lists)

    def most_similar(self, word: str, top_n: int = 5) -> List[Tuple[str, float]]:
        if word not in self.vocab or self.word_embeddings is None:
            return []
        idx = self.vocab[word]
        vec = self.word_embeddings[idx]
        sims = self.word_embeddings @ vec
        order = np.argsort(-sims)
        res = []
        for j in order:
            if j == idx:
                continue
            res.append((self.id2word[int(j)], round(float(sims[j]), 4)))
            if len(res) >= top_n:
                break
        return res

    def save(self, vocab_path: str, arrays_path: str) -> None:
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
        np.savez_compressed(
            arrays_path,
            word_embeddings=self.word_embeddings,
            ppmi_matrix=self.ppmi_matrix,
        )

    @classmethod
    def load(cls, vocab_path: str, arrays_path: str) -> "PPMISVDVectorizer":
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        data = np.load(arrays_path)
        word_emb = data["word_embeddings"]
        obj = cls(embedding_dim=word_emb.shape[1])
        obj.vocab = vocab
        obj.id2word = {int(i): w for w, i in vocab.items()}
        obj.word_embeddings = word_emb
        obj.ppmi_matrix = data["ppmi_matrix"]
        return obj
