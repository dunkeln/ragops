from __future__ import annotations

from pathlib import Path

from langchain_openai import ChatOpenAI

from ragops import ROOT, load_env, logger
from ragops.contracts import EvalGen, HarnessResult
from ragops.core.bench.main import (
    generate_eval_items,
    run_ragas_benchmark,
    score_eval_items,
)
from ragops.core.index import build_index, load_index
from ragops.core.ingest import ingest_path


def run_harness(
    sample_path: Path | None = None,
    out_path: Path | None = None,
    n: int = 10,
    k: int = 10,
    rebuild_index: bool = True,
    run_ragas: bool = False,
) -> HarnessResult:
    load_env()
    sample_path = sample_path or Path(ROOT / "src/ragops/core/sample")
    out_path = out_path or Path(ROOT / "src/ragops/core/out")

    logger.info(
        "harness_start",
        extra={"sample_path": sample_path.as_posix(), "out_path": out_path.as_posix()},
    )

    docs = ingest_path(sample_path)
    if rebuild_index:
        build_index(docs, out_path)
    index = load_index(out_path)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    structured_llm = llm.with_structured_output(EvalGen)

    def llm_generate(prompt: str) -> EvalGen:
        return structured_llm.invoke(prompt)

    eval_items = generate_eval_items(docs, llm_generate, n=n)
    eval_results = score_eval_items(index, eval_items, k=k)
    hits = sum(1 for r in eval_results if r.hit)
    mrr = sum(r.mrr for r in eval_results) / (len(eval_results) or 1)
    total = len(eval_results)
    hit_at_k = hits / total if total else 0.0

    ragas = None
    if run_ragas:
        try:
            ragas = run_ragas_benchmark(eval_results, max_contexts=k)
        except ImportError as exc:
            logger.info("harness_ragas_missing", extra={"error": str(exc)})

    result = HarnessResult(
        eval_items=eval_items,
        eval_results=eval_results,
        ragas=ragas,
        hits=hits,
        total=total,
        hit_at_k=hit_at_k,
        mrr=mrr,
    )

    logger.info(
        "harness_done",
        extra={
            "hits": hits,
            "total": total,
            "hit_at_k": hit_at_k,
            "mrr": mrr,
            "ragas_enabled": run_ragas,
        },
    )
    return result


if __name__ == "__main__":
    result = run_harness()
    print(f"hit@10: {result.hits}/{result.total}")
    print(f"mrr: {result.mrr:.4f}")
    print(f"hits: {result.hits}")
