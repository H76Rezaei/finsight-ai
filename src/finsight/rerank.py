"""Rerankers: reorder the candidates from hybrid search with a model that reads question + chunk together
(tracker task 10).

The first search (BM25 + bge-m3, task 8) embeds question and chunk separately and compares vectors: fast, but the
model never sees both at once. A reranker ("cross-encoder") takes the pair (question, chunk) as one input and
returns a relevance score. It is too slow for 16k chunks, so it only reorders the top ~50 candidates:

    question -> hybrid search (top 50) -> reranker scores each pair -> new top 10

Two multilingual models are implemented (the app must handle German questions over English reports):

- ``BgeReranker``: BAAI/bge-reranker-v2-m3, a classic cross-encoder (XLM-RoBERTa, built on bge-m3) that outputs
  one logit per pair.
- ``QwenReranker``: Qwen/Qwen3-Reranker-0.6B, a small LLM asked "does the document meet the query? yes/no";
  the score is P(yes). It takes a task instruction (``INSTRUCTION``).

Both run in bfloat16 on CPU (the sandbox has AMX bf16 units, as for the embeddings in task 6).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from finsight.retrieval import Hit


class Reranker(Protocol):
    name: str

    def scores(self, question: str, texts: list[str]) -> list[float]: ...


def with_header(hit: Hit) -> str:
    """Chunk text with a first line naming its report, page and section, e.g.
    "Commerzbank annual report 2024, PDF page 47, section: ...". Chunk texts don't name their bank (D10), so
    without it the reranker can't tell a Commerzbank chunk from a Deutsche Bank one (experiments/rerank)."""
    from finsight.generate import source_title
    return f"{source_title(hit)}\n{hit.text}"


def rerank(reranker: Reranker, question: str, hits: list[Hit], top: int = 10, header: bool = True) -> list[Hit]:
    """Score every (question, chunk) pair and return the best ``top`` hits, best first.

    ``header`` puts the report/page/section line in front of each chunk text (see ``with_header``).
    Returned hits keep their chunk fields; ``score`` becomes the reranker score and ``method`` "rerank".
    Ties keep the input (hybrid) order, so the result is stable.
    """
    if not hits:
        return []
    s = reranker.scores(question, [with_header(h) if header else h.text for h in hits])
    order = sorted(range(len(hits)), key=lambda i: -s[i])  # sorted() is stable: ties keep hybrid order
    return [replace(hits[i], score=float(s[i]), method="rerank") for i in order[:top]]


class BgeReranker:
    name = "bge-reranker-v2-m3"

    def __init__(self, model_id: str = "BAAI/bge-reranker-v2-m3", max_length: int = 1024, batch_size: int = 8):
        import torch
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_id, max_length=max_length, model_kwargs={"dtype": torch.bfloat16})
        self.batch_size = batch_size

    def scores(self, question: str, texts: list[str]) -> list[float]:
        # CrossEncoder applies its default sigmoid: score in 0..1; only the order matters here
        out = self.model.predict([(question, t) for t in texts], batch_size=self.batch_size, convert_to_numpy=True)
        return [float(x) for x in out]


INSTRUCTION = ("Given a question about a bank's annual report, judge whether the passage contains information "
               "that answers the question")


class QwenReranker:
    """Qwen3-Reranker as documented on its model card: chat-formatted prompt, score = P("yes") at the last token."""

    name = "qwen3-reranker-0.6b"
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, model_id: str = "Qwen/Qwen3-Reranker-0.6B", instruction: str = INSTRUCTION,
                 max_length: int = 1024, batch_size: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix_ids = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.instruction, self.max_length, self.batch_size = instruction, max_length, batch_size

    def _batch(self, question: str, texts: list[str]):
        body_max = self.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        pairs = [f"<Instruct>: {self.instruction}\n<Query>: {question}\n<Document>: {t}" for t in texts]
        enc = self.tok(pairs, padding=False, truncation="longest_first", max_length=body_max,
                       add_special_tokens=False, return_attention_mask=False)
        ids = [self.prefix_ids + x + self.suffix_ids for x in enc["input_ids"]]
        return self.tok.pad({"input_ids": ids}, padding=True, return_tensors="pt")

    def scores(self, question: str, texts: list[str]) -> list[float]:
        torch = self.torch
        out: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self._batch(question, texts[i:i + self.batch_size])
                logits = self.model(**batch).logits[:, -1, :]
                two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
                out.extend(torch.log_softmax(two, dim=1)[:, 1].exp().tolist())
        return out


def load_reranker(name: str) -> Reranker:
    if name in ("bge", "bge-reranker-v2-m3"):
        return BgeReranker()
    if name in ("qwen3", "qwen3-reranker-0.6b"):
        return QwenReranker()
    raise ValueError(f"unknown reranker {name!r}")
