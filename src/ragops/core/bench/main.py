from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Callable

from langchain_openai import ChatOpenAI

from ragops import ROOT, load_env, logger
from ragops.contracts import EvalGen, EvalItem, EvalResult, RagasSample, RagasScore, RagasSummary
from ragops.core.ingest import ingest_path
from ragops.core.index import build_index, load_index
from ragops.core.retrieve import merged_retrieve


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _fallback_item(doc) -> EvalItem:
    quote = doc.page_content[:240].strip()
    query = f"What does the document say about: {quote[:80]}?"
    return EvalItem(
        query=query,
        quote=quote,
        source=doc.metadata.get("source", "N/A"),
        chunk_uid=doc.metadata.get("chunk_uid", "N/A"),
    )


def generate_eval_items(docs, llm_generate: Callable[[str], EvalGen], n=10) -> list[EvalItem]:
    if not docs:
        return []
    sample = random.sample(docs, k=min(n, len(docs)))
    items = []
    logger.info("eval_generate_start", extra={"documents": len(sample)})
    for doc in sample:
        prompt = (
            "Given the following document chunk, produce JSON with keys "
            "`query` (a natural language question) and `quote` (an exact "
            "verbatim quote from the chunk that supports the answer). "
            "Return JSON only.\n\n"
            f"CHUNK:\n{doc.page_content}"
        )
        try:
            payload = llm_generate(prompt)
            items.append(
                EvalItem(
                    query=payload.query,
                    quote=payload.quote,
                    source=doc.metadata.get("source", "N/A"),
                    chunk_uid=doc.metadata.get("chunk_uid", "N/A"),
                )
            )
        except Exception:
            logger.info("eval_generate_fallback", extra={"chunk_uid": doc.metadata.get("chunk_uid", "N/A")})
            items.append(_fallback_item(doc))
    logger.info("eval_generate_done", extra={"items": len(items)})
    return items


def score_eval_items(index, items: list[EvalItem], k=10) -> list[EvalResult]:
    logger.info("eval_score_start", extra={"items": len(items), "k": k})
    results = []
    for item in items:
        retrieved = merged_retrieve(index, item.query, k=k)

        hit = False
        matched_uid = "N/A"
        matched_rank = -1
        for rank, res in enumerate(retrieved, start=1):
            if _normalize(item.quote) in _normalize(res.doc.page_content):
                hit = True
                matched_uid = res.doc.metadata.get("chunk_uid", "N/A")
                matched_rank = rank
                break
        recall_at_k = 1.0 if hit else 0.0
        hit_at_k = 1.0 if hit else 0.0
        mrr = 1 / matched_rank if matched_rank > 0 else 0.0
        results.append(
            EvalResult(
                item=item.model_dump(),
                hit=hit,
                matched_chunk_uid=matched_uid,
                matched_rank=matched_rank,
                recall_at_k=recall_at_k,
                mrr=mrr,
                hit_at_k=hit_at_k,
                retrievals=[r.model_dump() for r in retrieved],
            )
        )
    logger.info(
        "eval_score_done",
        extra={"items": len(items), "hits": sum(1 for r in results if r.hit)},
    )
    return results


def build_ragas_samples(
    eval_results: list[EvalResult],
    max_contexts: int | None = None,
    answer_fn: Callable[[EvalItem, list[str]], str] | None = None,
) -> list[RagasSample]:
    samples: list[RagasSample] = []
    for result in eval_results:
        item = result.item
        if isinstance(item, dict):
            item = EvalItem(**item)
        contexts: list[str] = []
        for retrieval in result.retrievals:
            doc = getattr(retrieval, "doc", None)
            if doc is None and isinstance(retrieval, dict):
                doc = retrieval.get("doc")
            page_content = getattr(doc, "page_content", None)
            if page_content is None and isinstance(doc, dict):
                page_content = doc.get("page_content", "")
            if page_content:
                contexts.append(page_content)
        if max_contexts is not None:
            contexts = contexts[:max_contexts]
        answer = item.quote
        if answer_fn:
            try:
                answer = answer_fn(item, contexts)
            except Exception:
                answer = item.quote

        samples.append(
            RagasSample(
                question=item.query,
                answer=answer,
                ground_truth=item.quote,
                contexts=contexts,
                source=item.source,
                chunk_uid=item.chunk_uid,
            )
        )
    return samples


def run_ragas_benchmark(
    eval_results: list[EvalResult],
    *,
    max_contexts: int | None = None,
    answer_fn: Callable[[EvalItem, list[str]], str] | None = None,
    llm=None,
    embeddings=None,
    metrics=None,
) -> RagasSummary:
    samples = build_ragas_samples(
        eval_results, max_contexts=max_contexts, answer_fn=answer_fn
    )
    if not samples:
        return RagasSummary(metrics={}, samples=[])

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("ragas dependencies are not installed") from exc

    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    if embeddings is None:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    if metrics is None:
        metrics = [context_precision, context_recall, faithfulness, answer_relevancy]

    payload = [
        {
            "question": sample.question,
            "answer": sample.answer,
            "ground_truth": sample.ground_truth,
            "contexts": sample.contexts,
        }
        for sample in samples
    ]
    dataset = Dataset.from_list(payload)
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )

    summary: dict[str, float] = {}
    scores: list[RagasScore] = []
    if hasattr(result, "to_pandas"):
        df = result.to_pandas()
        metric_cols = [
            col
            for col in df.columns
            if col not in {"question", "answer", "contexts", "ground_truth"}
        ]
        for col in metric_cols:
            try:
                summary[col] = float(df[col].mean())
            except Exception:
                continue
        for idx, row in df.iterrows():
            metrics_row = {}
            for col in metric_cols:
                try:
                    metrics_row[col] = float(row[col])
                except Exception:
                    continue
            scores.append(RagasScore(sample=samples[idx], metrics=metrics_row))
    elif hasattr(result, "scores"):
        try:
            summary = {k: float(v) for k, v in result.scores.items()}
        except Exception:
            summary = {}

    return RagasSummary(metrics=summary, samples=scores)


if __name__ == "__main__":
    load_env()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    structured_llm = llm.with_structured_output(EvalGen)

    def llm_generate(prompt: str) -> EvalGen:
        return structured_llm.invoke(prompt)

    out_path = Path(ROOT / "src/ragops/core/out")
    docs = ingest_path(Path(ROOT / "src/ragops/core/sample"))
    build_index(docs, out_path)
    index = load_index(out_path)

    eval_items = generate_eval_items(docs, llm_generate, n=10)
    scored = score_eval_items(index, eval_items, k=10)
    hits = sum(1 for r in scored if r.hit)
    print(f"hit@10: {hits}/{len(scored)}")
