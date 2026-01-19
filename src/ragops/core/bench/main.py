from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Callable

from langchain_openai import ChatOpenAI

from ragops import ROOT, load_env, logger
from ragops.contracts import EvalGen, EvalItem, EvalResult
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
