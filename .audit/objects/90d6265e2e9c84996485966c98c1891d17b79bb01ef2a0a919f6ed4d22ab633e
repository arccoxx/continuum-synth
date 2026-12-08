"""ConceptNet Numberbatch embedding hook.

load_numberbatch(path) reads the official text format (.txt or .txt.gz; header
"N D", then "term v1 ... vD"; multilingual "/c/en/term" keys are also accepted)
with optional `limit` / `vocab` filters so the 300-dim English file (~325 MB gz)
can be streamed without loading everything.

Resolution order: explicit path -> $CONTINUUM_NUMBERBATCH -> bundled mini sample
(continuum/data/numberbatch_mini.txt, a filtered excerpt of numberbatch-en-19.08,
CC BY-SA 4.0, ConceptNet / Luminoso) -> deterministic hashed vectors.
Out-of-vocabulary words fall back to hashed vectors and are reported as such.
"""
from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

MINI_PATH = Path(__file__).resolve().parent.parent / "data" / "numberbatch_mini.txt"


def hashed_embedding(word: str, dim: int = 300) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(word.lower().encode()).digest()[:8], "little")
    v = np.random.default_rng(seed).standard_normal(dim)
    return v / np.linalg.norm(v)


class Embeddings:
    def __init__(self, vectors: Dict[str, np.ndarray], dim: int, source: str):
        self.vectors = vectors
        self.dim = dim
        self.source = source

    def __contains__(self, word: str) -> bool:
        return self._key(word) in self.vectors

    def __len__(self) -> int:
        return len(self.vectors)

    @staticmethod
    def _key(word: str) -> str:
        return word.lower().strip().replace(" ", "_")

    def get(self, word: str) -> np.ndarray:
        k = self._key(word)
        if k in self.vectors:
            return self.vectors[k]
        return hashed_embedding(k, self.dim)

    def lookup(self, word: str):
        """(vector, source) where source is self.source or 'hash-fallback'."""
        k = self._key(word)
        if k in self.vectors:
            return self.vectors[k], self.source
        return hashed_embedding(k, self.dim), "hash-fallback"

    def similarity(self, a: str, b: str) -> float:
        x, y = self.get(a), self.get(b)
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    def most_similar(self, word: str, k: int = 5):
        q = self.get(word)
        q = q / (np.linalg.norm(q) + 1e-12)
        scores = [(w, float(v @ q / (np.linalg.norm(v) + 1e-12))) for w, v in self.vectors.items()
                  if w != self._key(word)]
        return sorted(scores, key=lambda t: -t[1])[:k]


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")


def read_numberbatch(path, limit: Optional[int] = None, vocab: Optional[Iterable[str]] = None,
                     lang: str = "en") -> Embeddings:
    want = {Embeddings._key(w) for w in vocab} if vocab is not None else None
    vecs: Dict[str, np.ndarray] = {}
    dim = 0
    prefix = f"/c/{lang}/"
    with _open(Path(path)) as f:
        for i, line in enumerate(f):
            parts = line.rstrip("\n").split(" ")
            if i == 0 and len(parts) == 2 and parts[0].isdigit():
                dim = int(parts[1])
                continue
            term = parts[0]
            if term.startswith("/c/"):
                if not term.startswith(prefix):
                    continue
                term = term[len(prefix):]
            if want is not None and term not in want:
                continue
            v = np.asarray(parts[1:], dtype=np.float32)
            dim = dim or v.size
            vecs[term] = v
            if limit is not None and len(vecs) >= limit:
                break
            if want is not None and len(vecs) == len(want):
                break
    return Embeddings(vecs, dim or 300, f"numberbatch:{Path(path).name}")


def load_numberbatch(path=None, limit: Optional[int] = None, vocab=None) -> Embeddings:
    cand = path or os.environ.get("CONTINUUM_NUMBERBATCH")
    if cand and Path(cand).exists():
        return read_numberbatch(cand, limit, vocab)
    if MINI_PATH.exists():
        e = read_numberbatch(MINI_PATH, limit, vocab)
        e.source = "numberbatch-mini"
        return e
    return Embeddings({}, 300, "hash-fallback")
