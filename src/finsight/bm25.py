"""BM25 keyword search over chunks (tracker task 7).

Score of a chunk for a query = sum over the query's distinct terms t that the chunk contains of

    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_length / average_chunk_length))

with idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)) (N chunks, n_t chunks containing t; the Lucene form,
never negative). tf = how often t occurs in the chunk. k1 = 1.5 (how fast repeats stop helping),
b = 0.75 (how much long chunks are penalised).

The weight part (everything but idf) is computed once at build time and stored as a sparse matrix
chunks x terms, so a query is a sparse matrix-vector product (milliseconds for ~10k chunks).

Tokenisation (``tokenize``), same for chunks and queries:

1. "FY2024", "FY 2024", "FY24" -> "2024" (questions say FY2024, reports mostly say 2024).
2. Possessive "'s" is dropped ("ING's" -> "ING").
3. Lower case; tokens are numbers with inner separators kept whole ("30.1", "12,121", "2024") or runs of
   letters and digits ("cet1", "tier", "1", "ratio2"). Hyphens and other punctuation split words.
4. English stop words removed; English Snowball stemming ("revenues" -> "revenu", "activities" -> "activ").

Footnote markers glued to words ("ratio2") are left as they are (D2 in docs/decisions.md).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import Stemmer
from scipy import sparse

from finsight.chunks import Chunk
from finsight.retrieval import Hit

STOP = frozenset("""a an and are as at be by did do does for from had has have how in is it its of on or
than that the their there these this to was were what which who with""".split())

_FY = re.compile(r"\bFY\s?(\d{4}|\d{2})\b", re.IGNORECASE)
_POSSESSIVE = re.compile(r"(\w)['’]s\b")
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W_]+")
_STEMMER = Stemmer.Stemmer("english")


def _fy(m: re.Match) -> str:
    y = m.group(1)
    return y if len(y) == 4 else "20" + y


def tokenize(text: str) -> list[str]:
    text = _POSSESSIVE.sub(r"\1", _FY.sub(_fy, text))
    words = [t for t in _TOKEN.findall(text.lower()) if t not in STOP]
    return _STEMMER.stemWords(words)


class BM25Index:
    def __init__(self, weights: sparse.csc_matrix, vocab: dict[str, int], idf: np.ndarray,
                 meta: list[dict], k1: float, b: float):
        self.weights, self.vocab, self.idf, self.meta, self.k1, self.b = weights, vocab, idf, meta, k1, b
        self._doc_of = np.array([m["doc_id"] for m in meta])

    @classmethod
    def build(cls, chunks: Iterable[Chunk], k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        chunks = list(chunks)
        vocab: dict[str, int] = {}
        rows, cols, tfs, lengths = [], [], [], []
        for i, c in enumerate(chunks):
            toks = tokenize(c.text)
            lengths.append(len(toks))
            for term, tf in Counter(toks).items():
                rows.append(i)
                cols.append(vocab.setdefault(term, len(vocab)))
                tfs.append(tf)
        n = len(chunks)
        tf = np.asarray(tfs, dtype=np.float64)
        dl = np.asarray(lengths, dtype=np.float64)
        avgdl = dl.mean() if n else 1.0
        w = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / avgdl))
        weights = sparse.csc_matrix((w, (rows, cols)), shape=(n, len(vocab)))
        df = np.bincount(cols, minlength=len(vocab))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        meta = [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "page": c.page, "section": c.section,
                 "text": c.text} for c in chunks]
        return cls(weights, vocab, idf, meta, k1, b)

    def __len__(self) -> int:
        return len(self.meta)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk (0 for chunks sharing no term with the query)."""
        terms = [self.vocab[t] for t in dict.fromkeys(tokenize(query)) if t in self.vocab]
        if not terms:
            return np.zeros(len(self))
        return self.weights[:, terms] @ self.idf[terms]

    def search(self, query: str, k: int = 10, doc_ids: list[str] | None = None) -> list[Hit]:
        """Top-k chunks, best first; only chunks with score > 0. ``doc_ids`` limits the search to those
        reports (None = all; [] = none). Ties keep chunk order (stable)."""
        s = self.scores(query)
        mask = s > 0
        if doc_ids is not None:
            mask &= np.isin(self._doc_of, doc_ids)
        idx = np.flatnonzero(mask)
        top = idx[np.argsort(-s[idx], kind="stable")[:k]]
        return [Hit(**self.meta[i], score=float(s[i]), method="bm25") for i in top]

    # --- saving / loading -------------------------------------------------------------------------
    def save(self, folder: Path | str) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(folder / "weights.npz", self.weights)
        np.save(folder / "idf.npy", self.idf)
        (folder / "index.json").write_text(json.dumps({"k1": self.k1, "b": self.b, "vocab": self.vocab}),
                                           encoding="utf-8")
        with open(folder / "chunks.jsonl", "w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, folder: Path | str) -> "BM25Index":
        folder = Path(folder)
        info = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        with open(folder / "chunks.jsonl", encoding="utf-8") as f:
            meta = [json.loads(line) for line in f]
        return cls(sparse.load_npz(folder / "weights.npz").tocsc(), info["vocab"], np.load(folder / "idf.npy"),
                   meta, info["k1"], info["b"])
