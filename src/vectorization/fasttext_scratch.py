"""
FASE 3 · Vectorización Opción B: FastText Propio (Skip-Gram + n-gramas de caracteres)
Implementado 100% desde cero en PyTorch con Negative Sampling.
Tolera variaciones morfológicas y errores tipográficos ("hamburgesa", "burger", "papitas").
"""

import json
import zlib
from collections import Counter
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import normalize


def extract_char_ngrams(word: str, min_n: int = 3, max_n: int = 5) -> List[str]:
    """Extrae n-gramas de caracteres con delimitadores de inicio/fin."""
    padded = f"<{word}>"
    ngrams = []
    for n in range(min_n, max_n + 1):
        if len(padded) < n:
            continue
        for i in range(len(padded) - n + 1):
            ngrams.append(padded[i : i + n])
    return ngrams


def hash_ngram(ngram: str, num_buckets: int) -> int:
    """Hashing determinista (CRC32) para mapear n-gramas a buckets."""
    return zlib.crc32(ngram.encode("utf-8")) % num_buckets


class FastTextSkipGramModel(nn.Module):
    """Arquitectura Skip-Gram con representación de palabra + subpalabras (n-gramas)."""

    def __init__(self, vocab_size: int, num_buckets: int, embedding_dim: int):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, embedding_dim)
        self.subword_emb = nn.Embedding(num_buckets, embedding_dim)
        self.ctx_emb = nn.Embedding(vocab_size, embedding_dim)

        init_range = 0.5 / embedding_dim
        nn.init.uniform_(self.word_emb.weight, -init_range, init_range)
        nn.init.uniform_(self.subword_emb.weight, -init_range, init_range)
        nn.init.zeros_(self.ctx_emb.weight)

    def encode_center(self, word_ids: torch.Tensor, subword_ids: torch.Tensor, subword_mask: torch.Tensor) -> torch.Tensor:
        """
        word_ids: [B] (-1 si OOV puro)
        subword_ids: [B, M]
        subword_mask: [B, M] float (1.0 válido, 0.0 pad)
        """
        sw_vecs = self.subword_emb(subword_ids) * subword_mask.unsqueeze(-1)
        sw_sum = sw_vecs.sum(dim=1)
        counts = subword_mask.sum(dim=1, keepdim=True)

        valid_word = word_ids >= 0
        safe_word_ids = torch.clamp(word_ids, min=0)
        w_vec = self.word_emb(safe_word_ids) * valid_word.unsqueeze(-1).float()
        counts = counts + valid_word.unsqueeze(-1).float()

        return (w_vec + sw_sum) / torch.clamp(counts, min=1.0)

    def forward(
        self,
        center_word_ids: torch.Tensor,
        center_subwords: torch.Tensor,
        center_mask: torch.Tensor,
        pos_ctx_ids: torch.Tensor,
        neg_ctx_ids: torch.Tensor,
    ) -> torch.Tensor:
        v_center = self.encode_center(center_word_ids, center_subwords, center_mask)  # [B, D]
        v_pos = self.ctx_emb(pos_ctx_ids)  # [B, D]
        v_neg = self.ctx_emb(neg_ctx_ids)  # [B, K, D]

        pos_score = torch.sum(v_center * v_pos, dim=-1)
        pos_loss = F.logsigmoid(pos_score)

        neg_score = torch.bmm(v_neg, v_center.unsqueeze(-1)).squeeze(-1)  # [B, K]
        neg_loss = torch.sum(F.logsigmoid(-neg_score), dim=-1)

        return -torch.mean(pos_loss + neg_loss)


class FastTextScratchVectorizer:
    """Wrapper estilo scikit-learn para entrenar FastText propio y vectorizar pedidos."""

    def __init__(
        self,
        embedding_dim: int = 64,
        window_size: int = 4,
        min_freq: int = 1,
        min_n: int = 3,
        max_n: int = 5,
        num_buckets: int = 2048,
        neg_samples: int = 5,
        epochs: int = 25,
        batch_size: int = 512,
        lr: float = 0.01,
        seed: int = 42,
    ):
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.min_freq = min_freq
        self.min_n = min_n
        self.max_n = max_n
        self.num_buckets = num_buckets
        self.neg_samples = neg_samples
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

        self.vocab: Dict[str, int] = {}
        self.id2word: Dict[int, str] = {}
        self.model: Optional[FastTextSkipGramModel] = None
        self.word_subword_cache: Dict[str, List[int]] = {}

    def _get_subword_buckets(self, word: str) -> List[int]:
        if word not in self.word_subword_cache:
            ngrams = extract_char_ngrams(word, self.min_n, self.max_n)
            buckets = [hash_ngram(ng, self.num_buckets) for ng in ngrams]
            if not buckets:
                buckets = [hash_ngram(word, self.num_buckets)]
            self.word_subword_cache[word] = buckets
        return self.word_subword_cache[word]

    def _pad_subwords(self, words: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        b_lists = [self._get_subword_buckets(w) for w in words]
        max_len = max(len(b) for b in b_lists)
        arr = np.zeros((len(words), max_len), dtype=np.int64)
        mask = np.zeros((len(words), max_len), dtype=np.float32)
        for i, b in enumerate(b_lists):
            arr[i, : len(b)] = b
            mask[i, : len(b)] = 1.0
        return torch.from_numpy(arr), torch.from_numpy(mask)

    def fit(self, token_lists: List[List[str]]) -> "FastTextScratchVectorizer":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        freqs = Counter(tok for doc in token_lists for tok in doc)
        words = sorted([w for w, c in freqs.items() if c >= self.min_freq])
        self.vocab = {w: i for i, w in enumerate(words)}
        self.id2word = {i: w for w, i in self.vocab.items()}
        v_size = len(self.vocab)

        # Distribución unigrama suavizada (f^0.75) para Negative Sampling
        counts = np.array([freqs[self.id2word[i]] for i in range(v_size)], dtype=np.float64)
        neg_probs = np.power(counts, 0.75)
        neg_probs /= neg_probs.sum()

        # Generar pares (center_word, context_word_id)
        pairs: List[Tuple[str, int]] = []
        for doc in token_lists:
            filtered = [w for w in doc if w in self.vocab]
            n = len(filtered)
            for i, cw in enumerate(filtered):
                start = max(0, i - self.window_size)
                end = min(n, i + self.window_size + 1)
                for j in range(start, end):
                    if i == j:
                        continue
                    pairs.append((cw, self.vocab[filtered[j]]))

        self.model = FastTextSkipGramModel(v_size, self.num_buckets, self.embedding_dim)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        rng = np.random.default_rng(self.seed)
        n_pairs = len(pairs)
        center_words_all = [p[0] for p in pairs]
        center_ids_all = np.array([self.vocab[w] for w in center_words_all], dtype=np.int64)
        pos_ids_all = np.array([p[1] for p in pairs], dtype=np.int64)

        # Pre-paddear subwords de todo el vocabulario para indexación rápida
        vocab_words = [self.id2word[i] for i in range(v_size)]
        vocab_sw_tensor, vocab_mask_tensor = self._pad_subwords(vocab_words)

        self.model.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n_pairs)
            for start_idx in range(0, n_pairs, self.batch_size):
                idx = perm[start_idx : start_idx + self.batch_size]
                c_ids = torch.from_numpy(center_ids_all[idx])
                p_ids = torch.from_numpy(pos_ids_all[idx])
                sw_ids = vocab_sw_tensor[c_ids]
                sw_mask = vocab_mask_tensor[c_ids]

                neg_np = rng.choice(v_size, size=(len(idx), self.neg_samples), p=neg_probs)
                neg_ids = torch.from_numpy(neg_np.astype(np.int64))

                optimizer.zero_grad()
                loss = self.model(c_ids, sw_ids, sw_mask, p_ids, neg_ids)
                loss.backward()
                optimizer.step()

        self.model.eval()
        return self

    def get_word_vector(self, word: str) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Debe llamar a fit() antes de obtener vectores.")
        with torch.no_grad():
            wid = torch.tensor([self.vocab.get(word, -1)], dtype=torch.long)
            sw_ids, sw_mask = self._pad_subwords([word])
            vec = self.model.encode_center(wid, sw_ids, sw_mask).squeeze(0).numpy()
        return vec

    def transform(self, token_lists: List[List[str]]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Debe llamar a fit() antes de transform().")

        # Cachear embeddings de palabras vistas
        cache: Dict[str, np.ndarray] = {}
        unique_tokens = {tok for doc in token_lists for tok in doc}
        with torch.no_grad():
            unique_list = list(unique_tokens)
            if unique_list:
                wids = torch.tensor([self.vocab.get(w, -1) for w in unique_list], dtype=torch.long)
                sw_ids, sw_mask = self._pad_subwords(unique_list)
                vecs = self.model.encode_center(wids, sw_ids, sw_mask).numpy()
                for w, v in zip(unique_list, vecs):
                    cache[w] = v

        doc_vectors = np.zeros((len(token_lists), self.embedding_dim), dtype=np.float32)
        for i, doc in enumerate(token_lists):
            if doc:
                vecs = np.vstack([cache[w] for w in doc])
                doc_vectors[i] = vecs.mean(axis=0)
        return normalize(doc_vectors, norm="l2").astype(np.float32)

    def fit_transform(self, token_lists: List[List[str]]) -> np.ndarray:
        return self.fit(token_lists).transform(token_lists)

    def most_similar(self, word: str, top_n: int = 5) -> List[Tuple[str, float]]:
        if self.model is None or not self.vocab:
            return []
        target = self.get_word_vector(word)
        target = target / (np.linalg.norm(target) + 1e-12)

        vocab_words = [self.id2word[i] for i in range(len(self.vocab))]
        with torch.no_grad():
            wids = torch.arange(len(vocab_words), dtype=torch.long)
            sw_ids, sw_mask = self._pad_subwords(vocab_words)
            mat = self.model.encode_center(wids, sw_ids, sw_mask).numpy()
        mat = normalize(mat, norm="l2")
        sims = mat @ target
        order = np.argsort(-sims)
        res = []
        for idx in order:
            w = vocab_words[int(idx)]
            if w == word:
                continue
            res.append((w, round(float(sims[idx]), 4)))
            if len(res) >= top_n:
                break
        return res

    def save(self, model_path: str, vocab_path: str) -> None:
        if self.model is None:
            return
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "config": {
                    "vocab_size": len(self.vocab),
                    "num_buckets": self.num_buckets,
                    "embedding_dim": self.embedding_dim,
                    "min_n": self.min_n,
                    "max_n": self.max_n,
                },
            },
            model_path,
        )
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
