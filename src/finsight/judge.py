"""LLM-judge evaluation with DeepEval (tracker task 12, decision D14).

A second LLM (the "judge") scores each answer of the RAG pipeline. DeepEval splits every metric into small yes/no
verdicts and counts them, so each score is a number in [0, 1] with a written reason:

  faithfulness          claims in the answer that the retrieved chunks support / all claims      (answer vs chunks)
  answer_relevancy      statements in the answer that address the question / all statements      (answer vs question)
  contextual_precision  are the chunks that are useful for the reference answer ranked first?   (ranking of chunks)
  contextual_recall     statements of the reference answer found in some chunk / all statements (search coverage)
  answer_correctness    does the answer state the same facts as the reference answer? (GEval, our own steps below)

The first four never compare the answer with the reference answer, so a faithful answer built on the wrong chunk can
still be wrong. answer_correctness closes that gap; it is a custom GEval metric (the judge follows fixed evaluation
steps and gives a 0-10 score that DeepEval scales to 0-1). It also handles what key_fact_score (task 11) misses:
rounding ("EUR 7.3 billion" vs "EUR 7,287 million") and German number formats.

The judge is deliberately not the answer model (Claude Sonnet 5.5, D12): a model tends to grade its own answers
kindly. ``make_judge`` takes a spec "provider:model" so the judge can be swapped and compared:

    judge = make_judge("gemini:gemini-3.5-flash")      # key in FINSIGHT_GEMINI_API_KEY
    judge = make_judge("openai:gpt-6-luna")            # key in FINSIGHT_OPENAI_API_KEY
    judge = make_judge("claude:claude-haiku-5-5")      # only for smoke tests (same family as the answerer)

    case = make_case(question, answer_text, reference, contexts)
    scores = judge_case(case, make_metrics(judge))     # {"faithfulness": {"score": 1.0, "reason": "..."}, ...}
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # DeepEval sends usage telemetry unless opted out

METRICS = ("faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall", "answer_correctness")

CORRECTNESS_STEPS = [
    "Compare the facts in 'actual output' with the facts in 'expected output' (the reference answer). The question "
    "may be in German or English; judge the facts, not the language or wording.",
    "Numbers count as equal if they agree after unit conversion and normal rounding (EUR 7,287 million = EUR 7.29 "
    "billion = EUR 7.3 billion) or differ only in number format (7,287.5 = 7.287,5). A different year, bank, "
    "segment or unit than asked is a wrong fact.",
    "Heavily penalize any fact that contradicts the reference answer. Penalize missing facts that the reference "
    "answer needs to answer the question (for comparisons: both values and the direction of change).",
    "Extra details that are not in the reference answer do not lower the score unless they contradict it.",
    "If the reference answer says the information is not in the reports, the actual output is correct only if it "
    "also says so; offering the closest available information, as the reference does, raises the score. Stating a "
    "made-up value for the missing item is wrong.",
]

KEY_ENV = {
    "gemini": ("FINSIGHT_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("FINSIGHT_OPENAI_API_KEY", "OPENAI_API_KEY"),
    "claude": ("FINSIGHT_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
}


def _key(provider: str) -> str:
    for name in KEY_ENV[provider]:
        if os.environ.get(name):
            return os.environ[name]
    raise RuntimeError(f"No API key for the {provider} judge: set {KEY_ENV[provider][0]}.")


def make_judge(spec: str) -> Any:
    """A DeepEval model from "provider:model" (provider: gemini, openai or claude)."""
    provider, _, model = spec.partition(":")
    if provider not in KEY_ENV or not model:
        raise ValueError(f"judge spec must be 'gemini:<model>', 'openai:<model>' or 'claude:<model>', got {spec!r}")
    if provider == "gemini":
        from deepeval.models import GeminiModel
        return GeminiModel(model=model, api_key=_key(provider))
    if provider == "openai":
        from deepeval.models import OpenAIModel
        return OpenAIModel(model=model, api_key=_key(provider))
    from deepeval.models import AnthropicModel
    # ANTHROPIC_BASE_URL in hosted sessions points at the session proxy, so the public API is set explicitly.
    return AnthropicModel(model=model, api_key=_key(provider),
                          base_url=os.environ.get("FINSIGHT_ANTHROPIC_BASE_URL", "https://api.anthropic.com"))


def make_metrics(judge: Any, names: tuple[str, ...] = METRICS) -> dict[str, Any]:
    from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
                                  FaithfulnessMetric)
    from deepeval.metrics import GEval
    from deepeval.test_case import SingleTurnParams

    def correctness(**kw: Any) -> Any:
        return GEval(name="answer_correctness", evaluation_steps=CORRECTNESS_STEPS,
                     evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                                        SingleTurnParams.EXPECTED_OUTPUT], **kw)

    cls = {"answer_correctness": correctness, "faithfulness": FaithfulnessMetric, "answer_relevancy": AnswerRelevancyMetric,
           "contextual_precision": ContextualPrecisionMetric, "contextual_recall": ContextualRecallMetric}
    # async_mode=False: one metric at a time, in order; easier on rate limits and gives readable errors.
    return {n: cls[n](model=judge, async_mode=False, **({} if n == "answer_correctness" else {"include_reason": True}))
            for n in names}


def context_text(doc_id: str, page: int, text: str) -> str:
    """One retrieved chunk as the judge sees it: a short source line, then the chunk text. The source line lets the
    judge tell a 2023 report from a 2024 report when a table shows both years."""
    return f"[{doc_id}, PDF page {page}]\n{text}"


def make_case(question: str, answer: str, reference: str, contexts: list[str]) -> Any:
    from deepeval.test_case import LLMTestCase
    return LLMTestCase(input=question, actual_output=answer, expected_output=reference,
                       retrieval_context=contexts or ["(no chunks retrieved)"])


@dataclass
class MetricResult:
    score: float | None
    reason: str | None
    error: str | None = None
    cost: float | None = None

    def to_dict(self) -> dict:
        return {"score": self.score, "reason": self.reason, "error": self.error, "cost": self.cost}


def judge_case(case: Any, metrics: dict[str, Any]) -> dict[str, MetricResult]:
    """Run every metric on one test case. A failing metric (API error, unparsable judge reply) is recorded with its
    error and score None, so one bad call doesn't lose the rest of the run; summaries count those separately."""
    out: dict[str, MetricResult] = {}
    for name, metric in metrics.items():
        try:
            metric.measure(case)
            out[name] = MetricResult(float(metric.score), metric.reason, None,
                                     getattr(metric, "evaluation_cost", None))
        except Exception as e:  # noqa: BLE001 - record and continue
            out[name] = MetricResult(None, None, f"{type(e).__name__}: {e}"[:500])
    return out
