import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Any

import numpy as np


# Use a Unicode-friendly word tokenizer compatible with Python's stdlib 're'
try:
    TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)
except re.error:
    TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall((text or "").lower())


class VectorIndex:
    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.chunk_ids: List[int] = []
        self.chunk_texts: List[str] = []
        self.matrix: np.ndarray | None = None  # shape: (num_chunks, vocab_size)

    def build_from_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        # Build vocabulary and document frequency over chunks
        self.vocab.clear()
        self.chunk_ids = []
        self.chunk_texts = []

        # Collect term document frequencies
        df: Counter[str] = Counter()
        chunk_terms: List[Counter[str]] = []
        for ch in chunks:
            text = ch.get("text", "") or ""
            toks = tokenize(text)
            cnt = Counter(toks)
            chunk_terms.append(cnt)
            for term in cnt.keys():
                df[term] += 1
            self.chunk_ids.append(ch["id"])
            self.chunk_texts.append(text)

        if not chunk_terms:
            self.vocab = {}
            self.idf = None
            self.matrix = None
            return

        # Build vocab
        for term in df.keys():
            if term not in self.vocab:
                self.vocab[term] = len(self.vocab)

        V = len(self.vocab)
        N = len(chunk_terms)

        # Compute IDF vector
        idf_vec = np.zeros(V, dtype=np.float32)
        for term, idx in self.vocab.items():
            idf_vec[idx] = math.log((1 + N) / (1 + df[term])) + 1.0
        self.idf = idf_vec

        # Build TF-IDF matrix
        mat = np.zeros((N, V), dtype=np.float32)
        for i, cnt in enumerate(chunk_terms):
            if not cnt:
                continue
            max_tf = max(cnt.values())
            for term, tf in cnt.items():
                j = self.vocab.get(term)
                if j is None:
                    continue
                # use normalized term frequency
                mat[i, j] = (tf / max_tf) * idf_vec[j]
            # L2 normalize row
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        self.matrix = mat

    def _vectorize_query(self, text: str) -> np.ndarray:
        if not self.vocab or self.idf is None:
            return np.zeros((0,), dtype=np.float32)
        toks = tokenize(text)
        cnt = Counter(toks)
        if not cnt:
            return np.zeros((len(self.vocab),), dtype=np.float32)
        vec = np.zeros((len(self.vocab),), dtype=np.float32)
        max_tf = max(cnt.values())
        for term, tf in cnt.items():
            j = self.vocab.get(term)
            if j is None:
                continue
            vec[j] = (tf / max_tf) * self.idf[j]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def query(self, text: str, top_k: int = 4) -> List[Tuple[int, float, str]]:
        if self.matrix is None or self.idf is None or not self.vocab:
            return []
        q = self._vectorize_query(text)
        if q.shape[0] == 0:
            return []
        # cosine similarity = dot product since both are L2 normalized
        scores = self.matrix @ q
        top_k = max(1, min(top_k, len(scores)))
        idxs = np.argpartition(-scores, top_k - 1)[:top_k]
        # sort the selected indices by score descending
        idxs = idxs[np.argsort(-scores[idxs])]
        results: List[Tuple[int, float, str]] = []
        for i in idxs:
            results.append((int(self.chunk_ids[i]), float(scores[i]), self.chunk_texts[i]))
        return results
