"""bge-m3 dense + sparse vectors in one model pass (tracker task 8).

bge-m3 produces three kinds of output from the same transformer pass. We use two:

- **dense**: the [CLS] token's hidden state, L2-normalised (exactly what sentence-transformers returns, so the
  dense cache of task 6 stays valid).
- **sparse** ("lexical weights"): for every input token, ``relu(w · hidden_state + b)`` with the small linear
  layer ``sparse_linear.pt`` shipped in the model repo. A text becomes {token id: weight}; a repeated token keeps
  its highest weight; special tokens (<s>, </s>, <pad>, <unk>) are dropped. The score of a chunk for a query is
  the sum over shared tokens of query weight × chunk weight. This is the same as ``BGEM3FlagModel`` in the
  FlagEmbedding library, without adding that library as a dependency.

The sparse part works like a learned keyword search: the model decides how important each token is, and the
tokens are multilingual sub-words (XLM-RoBERTa vocabulary), so it is not tied to English stemming like BM25.

Sparse vectors are cached on disk like the dense ones (keyed by text hash, resumable).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from finsight.embed import CACHE_DIR, MODELS, VectorCache, _unit, text_hash

SPEC = MODELS["bge-m3"]
SparseVec = dict[int, float]


class BgeM3:
    def __init__(self, spec=SPEC):
        import torch
        from huggingface_hub import hf_hub_download

        from finsight.embed import load_model

        self.spec = spec
        self.model = load_model(spec)
        tok = self.model.tokenizer
        self.special = {tok.cls_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id}
        state = torch.load(hf_hub_download(spec.name, "sparse_linear.pt"), map_location="cpu")
        self.linear = torch.nn.Linear(state["weight"].shape[1], 1)
        self.linear.load_state_dict(state)
        self.linear.to(self.model.device, dtype=getattr(torch, spec.dtype))

    def encode(self, texts: list[str], batch_size: int = 16) -> tuple[np.ndarray, list[SparseVec]]:
        import torch

        dense, sparse_out = [], []
        for i in range(0, len(texts), batch_size):
            feats = self.model.preprocess(texts[i:i + batch_size])
            feats = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in feats.items()}
            with torch.inference_mode():
                out = self.model(feats)  # Transformer -> CLS pooling -> Normalize
                weights = torch.relu(self.linear(out["token_embeddings"])).squeeze(-1).float().cpu().numpy()
            dense.append(out["sentence_embedding"].float().cpu().numpy())
            ids = feats["input_ids"].cpu().numpy()
            mask = feats["attention_mask"].cpu().numpy()
            for row_ids, row_w, row_m in zip(ids, weights, mask):
                vec: SparseVec = {}
                for t, w, m in zip(row_ids.tolist(), row_w.tolist(), row_m.tolist()):
                    if m and t not in self.special and w > 0 and w > vec.get(t, 0.0):
                        vec[t] = w
                sparse_out.append(vec)
        return _unit(np.concatenate(dense)), sparse_out


class SparseCache:
    """Hash -> sparse vector on disk, in shards (ids, weights, offsets), same idea as ``VectorCache``."""

    def __init__(self, root: Path = CACHE_DIR, spec=SPEC):
        self.dir = root / (spec.slug + "__sparse")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vectors: dict[str, SparseVec] = {}
        for shard in sorted(self.dir.glob("shard_*.npz")):
            d = np.load(shard)
            off = d["offsets"]
            for j, h in enumerate(d["hashes"].tolist()):
                a, b = off[j], off[j + 1]
                self.vectors[h] = dict(zip(d["ids"][a:b].tolist(), d["weights"][a:b].tolist()))

    def add(self, texts: list[str], vecs: list[SparseVec]) -> None:
        hashes = [text_hash(t) for t in texts]
        ids = [np.array(list(v.keys()), dtype=np.int32) for v in vecs]
        ws = [np.array(list(v.values()), dtype=np.float32) for v in vecs]
        offsets = np.concatenate([[0], np.cumsum([len(x) for x in ids])])
        n = len(list(self.dir.glob("shard_*.npz")))
        tmp = self.dir / f"shard_{n:05d}.tmp.npz"
        np.savez(tmp, hashes=np.array(hashes), ids=np.concatenate(ids) if ids else np.array([], np.int32),
                 weights=np.concatenate(ws) if ws else np.array([], np.float32), offsets=offsets)
        tmp.rename(self.dir / f"shard_{n:05d}.npz")
        self.vectors.update(zip(hashes, vecs))

    def get(self, texts: list[str]) -> list[SparseVec]:
        return [self.vectors[text_hash(t)] for t in texts]


def fill_caches(m: BgeM3, dense: VectorCache, sparse: SparseCache, texts: list[str], batch: int = 64,
                time_budget_s: float | None = None, log=print) -> int:
    """Embed texts missing from either cache, longest first. Returns how many remain (0 = done)."""
    seen, todo = set(), []
    for t in texts:
        h = text_hash(t)
        if h not in seen and (h not in dense.vectors or h not in sparse.vectors):
            seen.add(h)
            todo.append(t)
    todo.sort(key=len, reverse=True)
    start = time.time()
    for i in range(0, len(todo), batch):
        if time_budget_s is not None and time.time() - start > time_budget_s:
            return len(todo) - i
        part = todo[i:i + batch]
        d, s = m.encode(part)
        dense.add(part, d)
        sparse.add(part, s)
        log(f"  {i + len(part)}/{len(todo)} embedded, {time.time() - start:.0f}s")
    return 0


def sparse_dot(q: SparseVec, d: SparseVec) -> float:
    return sum(w * d[t] for t, w in q.items() if t in d)
