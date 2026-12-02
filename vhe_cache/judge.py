import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .retry import call_with_transient_retry


@dataclass
class EvaluationResult:
    score: float
    evaluator: str
    passed: bool
    metadata: dict = field(default_factory=dict)


class Evaluator(ABC):
    name: str = "base"

    @abstractmethod
    async def evaluate(
        self,
        query: str,
        answer: str,
        context_chunks: list[str],
    ) -> EvaluationResult: ...


_PROMPT = """\
You are evaluating whether an AI assistant's answer is faithful to the provided context.

Context:
{context}

Question: {question}

Answer: {answer}

Rate the faithfulness of the answer to the context on a scale from 0.0 to 1.0:
- 1.0: Every claim in the answer is directly supported by the context
- 0.5: The answer is partially supported — some claims are grounded, others are not
- 0.0: The answer contradicts or introduces information absent from the context

Respond with only a valid JSON object — no markdown, no explanation outside JSON:
{{"score": <float 0.0-1.0>, "reasoning": "<one sentence>"}}"""


class LLMJudgeEvaluator(Evaluator):
    name = "llm_judge"

    def __init__(self, api_key: str, model: str, threshold: float) -> None:
        from openai import AsyncOpenAI
        self._client = AsyncOpenAI(
            api_key=api_key, timeout=90.0, max_retries=0,
        )
        self._model = model
        self._threshold = threshold

    async def evaluate(
        self,
        query: str,
        answer: str,
        context_chunks: list[str],
    ) -> EvaluationResult:
        if not context_chunks:
            return EvaluationResult(score=0.0, evaluator=self.name, passed=False,
                                    metadata={"reason": "no context"})

        context_text = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(context_chunks))
        prompt = _PROMPT.format(context=context_text, question=query, answer=answer)

        async def _call():
            return await self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )

        response, provider_calls = await call_with_transient_retry(_call)

        raw = response.choices[0].message.content.strip()
        usage = response.usage
        usage_metadata = {
            "provider_calls": provider_calls,
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
        try:
            parsed = json.loads(raw)
            score = float(parsed["score"])
            reasoning = parsed.get("reasoning", "")
        except (json.JSONDecodeError, KeyError, ValueError):
            return EvaluationResult(score=0.0, evaluator=self.name, passed=False,
                                    metadata={
                                        "raw_response": raw,
                                        "error": "parse_failed",
                                        **usage_metadata,
                                    })

        return EvaluationResult(
            score=score,
            evaluator=self.name,
            passed=score >= self._threshold,
            metadata={
                "reasoning": reasoning,
                "model": self._model,
                **usage_metadata,
            },
        )
