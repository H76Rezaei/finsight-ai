"""Embedding models and a resumable on-disk cache of chunk vectors (tracker task 6).

Vectors are cached per model, keyed by a hash of the chunk text, so
- a crashed or time-limited run continues where it stopped, and
- chunks that are identical in both variants (no overlap / overlap) are embedded only once.

Cache layout: data/processed/embeddings/<model_slug>/shard_00000.npz  (keys: hashes, vectors)
All vectors are L2-normalised in float32 (again after a bfloat16 model, whose own normalisation leaves norms off
by up to ~0.3%), so cosine similarity = dot product and matches Qdrant's cosine scores.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from finsight.config import PROCESSED_DIR

CACHE_DIR = PROCESSED_DIR / "embeddings"


@dataclass(frozen=True)
class ModelSpec:
    name: str  # Hugging Face id
    query_prompt: str | None = None  # text put in front of questions (asymmetric models)
    query_prompt_name: str | None = None  # named prompt stored with the model (Qwen3)
    max_seq_length: int = 1024
    # bfloat16 is ~2.6x faster than float32 for Qwen3 on the sandbox CPU (it has AMX/bf16 units); vectors
    # were near-identical in a check on 40 chunks (cosine >= 0.998). On CPUs without bf16 support use float32.
    dtype: str = "float32"

    @property
    def slug(self) -> str:
        return self.name.replace("/", "__")


# Query prompts as documented on each model card. Chunks are embedded without a prompt.
MODELS = {
    "bge-small-en": ModelSpec("BAAI/bge-small-en-v1.5",
                              query_prompt="Represent this sentence for searching relevant passages: ",
                              max_seq_length=512),
    "bge-m3": ModelSpec("BAAI/bge-m3", dtype="bfloat16"),
    "qwen3-0.6b": ModelSpec("Qwen/Qwen3-Embedding-0.6B", query_prompt_name="query", dtype="bfloat16"),
}


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_model(spec: ModelSpec):
    from sentence_transformers import SentenceTransformer

    import torch

    model = SentenceTransformer(spec.name, model_kwargs={"dtype": getattr(torch, spec.dtype)})
    model.max_seq_length = spec.max_seq_length
    return model


def encode_queries(model, spec: ModelSpec, queries: list[str]) -> np.ndarray:
    kwargs = {"normalize_embeddings": True, "convert_to_numpy": True}
    if spec.query_prompt_name:
        kwargs["prompt_name"] = spec.query_prompt_name
    elif spec.query_prompt:
        kwargs["prompt"] = spec.query_prompt
    kwargs["convert_to_tensor"], kwargs["convert_to_numpy"] = True, False
    return _unit(model.encode(queries, **kwargs).float().cpu().numpy())


def _unit(vectors: np.ndarray) -> np.ndarray:
    vectors = vectors.astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class VectorCache:
    """Hash -> vector store on disk, written in shards so partial progress survives."""

    def __init__(self, spec: ModelSpec, root: Path = CACHE_DIR):
        self.dir = root / spec.slug
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vectors: dict[str, np.ndarray] = {}
        for shard in sorted(self.dir.glob("shard_*.npz")):
            data = np.load(shard)
            self.vectors.update(zip(data["hashes"].tolist(), data["vectors"]))

    def missing(self, texts: list[str]) -> list[str]:
        seen, out = set(), []
        for t in texts:
            h = text_hash(t)
            if h not in self.vectors and h not in seen:
                seen.add(h)
                out.append(t)
        return out

    def add(self, texts: list[str], vectors: np.ndarray) -> None:
        hashes = [text_hash(t) for t in texts]
        n = len(list(self.dir.glob("shard_*.npz")))
        tmp = self.dir / f"shard_{n:05d}.tmp.npz"
        np.savez(tmp, hashes=np.array(hashes), vectors=vectors.astype(np.float32))
        tmp.rename(self.dir / f"shard_{n:05d}.npz")  # atomic: a half-written shard is never loaded
        self.vectors.update(zip(hashes, vectors))

    def matrix(self, texts: list[str]) -> np.ndarray:
        return _unit(np.stack([self.vectors[text_hash(t)] for t in texts]))


def fill_cache(model, cache: VectorCache, texts: list[str], batch: int = 64,
               time_budget_s: float | None = None, log=print) -> int:
    """Embed texts not yet cached, longest first. Stops after time_budget_s. Returns how many remain."""
    todo = sorted(cache.missing(texts), key=len, reverse=True)
    start = time.time()
    for i in range(0, len(todo), batch):
        if time_budget_s is not None and time.time() - start > time_budget_s:
            return len(todo) - i
        part = todo[i:i + batch]
        vecs = model.encode(part, batch_size=16, normalize_embeddings=True, convert_to_tensor=True)
        cache.add(part, vecs.float().cpu().numpy())
        log(f"  {i + len(part)}/{len(todo)} embedded, {time.time() - start:.0f}s")
    return 0
