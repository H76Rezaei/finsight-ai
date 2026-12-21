"""LLM-judge evaluation with DeepEval (tracker task 12, decision D14).

A second LLM (the "judge") scores each answer of the RAG pipeline. DeepEval splits every metric into small yes/no
verdicts and counts them, so each score is a number in [0, 1] with a written reason:

  faithfulness          claims in the answer that the retrieved chunks support / all claims      (answer vs chunks)
  answer_relevancy      statements in the answer that address the question / all statements      (answer vs question)
                        - DROPPED from the default set on 2026-12-21 (owner, D14): it overlaps with correctness,
                          was the noisiest score and penalised prior-year info the owner wants. Still available
                          by name (ALL_METRICS) to re-score old runs.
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

    case = make_case(question, answer_text, reference, contexts)
    scores = judge_case(case, make_metrics(judge))     # {"faithfulness": {"score": 1.0, "reason": "..."}, ...}
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # DeepEval sends usage telemetry unless opted out

# Scores every run computes. answer_relevancy was dropped on 2026-12-21 (owner decision, D14).
METRICS = ("faithfulness", "contextual_precision", "contextual_recall", "answer_correctness")
ALL_METRICS = ("faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall", "answer_correctness")

CORRECTNESS_STEPS = [
    "Compare the facts in 'actual output' with the facts in 'expected output' (the reference answer). The question "
    "may be in German or English; judge the facts, not the language or wording.",
    "Numbers count as equal if they agree after unit conversion and normal rounding (EUR 7,287 million = EUR 7.29 "
    "billion = EUR 7.3 billion) or differ only in number format (7,287.5 = 7.287,5). A different year, bank, "
    "segment or unit than asked is a wrong fact.",
    "Heavily penalize any fact that contradicts the reference answer. Penalize missing facts that the reference "
    "answer needs to answer the question (for comparisons: both values and the direction of change).",
    "Extra details that are not in the reference answer do not lower the score unless they contradict it.",
    "If the reference answer says the information is not in the reports, the actual output is fully correct if it "
    "clearly says it did not find that information (owner's rule, D16); it does not need to offer the closest "
    "available information. If it does offer closer information, that information must not contradict the "
    "reference. Stating a made-up value for the missing item is wrong.",
]

KEY_ENV = {
    "gemini": ("FINSIGHT_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("FINSIGHT_OPENAI_API_KEY", "OPENAI_API_KEY"),
}


# USD per 1M tokens (paid tier, standard), thinking tokens billed as output. Source: ai.google.dev/pricing,
# checked 2026-12-16. Gemini 3.8 Flash doubles to 1.50 / 7.50 from 2027-01-01: update this table then.
PRICES = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.1-pro-preview": (2.00, 12.00),
}


class BudgetExceeded(RuntimeError):
    """Raised before a judge call once the spend recorded in the ledger is too close to the cap."""


class CostLedger:
    """Running spend, kept in a JSON file so the cap holds across resumed runs.

    Every LLM reply adds its token counts (from the provider's usage report, the same numbers billing uses) and
    their price. Before each call we check ``spent + margin < cap``; the margin covers one more call, so the total
    stays under the cap. Failed calls (503, timeouts) return no usage and are not billed by Google.

    One ledger can count several models (task 13: Claude answers and Gemini judging share one cap): pass ``model``
    and ``price`` (USD per 1M input / output tokens) to ``add``; without them the ledger's own prices are used.
    The file keeps totals plus a per-model breakdown.
    """

    def __init__(self, path: Path, cap_usd: float, price_in: float, price_out: float, margin_usd: float = 0.10):
        self.path, self.cap, self.margin = Path(path), cap_usd, margin_usd
        self.price_in, self.price_out = price_in, price_out
        self.lock = threading.Lock()
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            "usd": 0.0, "input_tokens": 0, "output_tokens": 0, "calls": 0}

    def check(self) -> None:
        if self.data["usd"] + self.margin >= self.cap:
            raise BudgetExceeded(f"spend ${self.data['usd']:.2f} is within ${self.margin:.2f} of the "
                                 f"${self.cap:.2f} cap; stopping")

    def add(self, input_tokens: int, output_tokens: int, model: str | None = None,
            price: tuple[float, float] | None = None) -> None:
        p_in, p_out = price or (self.price_in, self.price_out)
        usd = (input_tokens * p_in + output_tokens * p_out) / 1e6
        with self.lock:
            d = self.data
            d["input_tokens"] += input_tokens
            d["output_tokens"] += output_tokens
            d["calls"] += 1
            d["usd"] = round(d["usd"] + usd, 6)
            if model:
                m = d.setdefault("models", {}).setdefault(model, {"usd": 0.0, "input_tokens": 0, "output_tokens": 0,
                                                                  "calls": 0})
                m["input_tokens"] += input_tokens
                m["output_tokens"] += output_tokens
                m["calls"] += 1
                m["usd"] = round(m["usd"] + usd, 6)
            self.path.write_text(json.dumps(d, indent=1))


def _key(provider: str) -> str:
    for name in KEY_ENV[provider]:
        if os.environ.get(name):
            return os.environ[name]
    raise RuntimeError(f"No API key for the {provider} judge: set {KEY_ENV[provider][0]}.")


def make_judge(spec: str, ledger_path: Path | None = None, cap_usd: float | None = None) -> Any:
    """A DeepEval model from "provider:model" (provider: gemini or openai). Claude is not offered as a judge (D14).

    With ``cap_usd`` (Gemini only), every call is counted in a CostLedger at ``ledger_path`` and the judge raises
    BudgetExceeded before a call that could cross the cap."""
    provider, _, model = spec.partition(":")
    if provider not in KEY_ENV or not model:
        raise ValueError(f"judge spec must be 'gemini:<model>' or 'openai:<model>', got {spec!r}")
    if provider == "gemini":
        from deepeval.models import GeminiModel
        if cap_usd is None:
            return GeminiModel(model=model, api_key=_key(provider))
        if model not in PRICES:
            raise ValueError(f"no price for {model} in judge.PRICES; add it before running with a cost cap")
        ledger = CostLedger(ledger_path, cap_usd, *PRICES[model])

        class CappedGemini(GeminiModel):
            def generate(self, *a: Any, **kw: Any) -> Any:
                ledger.check()
                return super().generate(*a, **kw)

            async def a_generate(self, *a: Any, **kw: Any) -> Any:
                ledger.check()
                return await super().a_generate(*a, **kw)

            def _token_cost(self, response: Any) -> Any:
                u = getattr(response, "usage_metadata", None)
                ledger.add(getattr(u, "prompt_token_count", None) or 0,
                           (getattr(u, "candidates_token_count", None) or 0)
                           + (getattr(u, "thoughts_token_count", None) or 0), model=model)
                return super()._token_cost(response)

        judge = CappedGemini(model=model, api_key=_key(provider))
        judge.ledger = ledger
        return judge
    if cap_usd is not None:
        raise ValueError("cost cap is only implemented for the Gemini judge")
    from deepeval.models import OpenAIModel
    return OpenAIModel(model=model, api_key=_key(provider))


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
        except BudgetExceeded:
            raise  # stop the whole run, don't record it as a metric error
        except Exception as e:  # noqa: BLE001 - record and continue
            if "402" in str(e) and "credits are depleted" in str(e):  # Gemini prepaid balance used up: stop
                raise BudgetExceeded(f"Gemini account out of prepaid credit: {e}"[:300]) from e
            out[name] = MetricResult(None, None, f"{type(e).__name__}: {e}"[:500])
    return out
