"""Dense retrieval with a Sentence-Transformers bi-encoder and exact cosine search.

At 5k documents, exact search with one matrix product is faster and simpler than an
approximate index such as FAISS; the interface would stay the same with one.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class DenseIndex:
    def __init__(
        self,
        texts: list[str],
        model_name: str = DEFAULT_MODEL,
        cache_dir: Path | None = None,
        device: str | None = None,
        model=None,
    ) -> None:
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device)
        self.model = model
        key = hashlib.sha1(("\n".join(texts) + model_name).encode()).hexdigest()[:16]
        cache = cache_dir / f"emb_{key}.npy" if cache_dir else None
        if cache is not None and cache.exists():
            self.emb = np.load(cache)
        else:
            self.emb = self.encode(texts)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.emb)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = self.encode([query])[0]
        sims = self.emb @ q
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        return sorted(((int(i), float(sims[i])) for i in top), key=lambda x: -x[1])
