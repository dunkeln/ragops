from langchain_community.vectorstores import FAISS
from nltk import data as nltk_data
from nltk import download as nltk_download
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi

from ragops import ROOT, logger
from ragops.contracts import RetrievalResponse, Scores


def _sim_higher_is_better(index: FAISS) -> bool:
    distance_strategy = getattr(index, "distance_strategy", None)
    if distance_strategy is None:
        return False
    try:
        from langchain_community.vectorstores.utils import DistanceStrategy
    except ImportError:
        return False
    return distance_strategy != DistanceStrategy.EUCLIDEAN_DISTANCE


def cos_retrieve(index: FAISS, query, k=10):
    chunks = index.similarity_search_with_score(query, k)
    for idx, (doc, score) in enumerate(chunks):
        chunks[idx] = RetrievalResponse(
            query=query, doc=doc, scores={"sim_score": score}
        )
        
    return chunks


def bm25_retrieve(index: FAISS, query, k=10):
    data_dir = ROOT / ".nltk_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    nltk_data.path.append(data_dir.as_posix())
    try:
        nltk_data.find("tokenizers/punkt", paths=[data_dir.as_posix()])
    except LookupError:
        logger.info("nltk_download_punkt", extra={"path": data_dir.as_posix()})
        nltk_download("punkt", download_dir=data_dir.as_posix(), quiet=True)
    try:
        nltk_data.find("tokenizers/punkt_tab/english", paths=[data_dir.as_posix()])
    except LookupError:
        logger.info("nltk_download_punkt_tab", extra={"path": data_dir.as_posix()})
        nltk_download("punkt_tab", download_dir=data_dir.as_posix(), quiet=True)

    docs = list(index.docstore._dict.values())
    if not docs:
        return []

    tokenized_corpus = [word_tokenize(doc.page_content.lower()) for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(word_tokenize(query.lower()))
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:k]

    return [
        RetrievalResponse(query=query, doc=docs[idx], scores={"bm25_score": float(score)})
        for idx, score in ranked
    ]


def merged_retrieve(index: FAISS, query, k=10, alpha=0.3, k_=60):
    sim_results = cos_retrieve(index, query, k=k)
    bm25_results = bm25_retrieve(index, query, k=k)

    merged = {}
    for result in sim_results:
        chunk_uid = result.doc.metadata.get("chunk_uid")
        merged[chunk_uid] = RetrievalResponse(
            query=query,
            doc=result.doc,
            scores={"sim_score": result.scores.sim_score},
        )

    for result in bm25_results:
        chunk_uid = result.doc.metadata.get("chunk_uid")
        if chunk_uid in merged:
            merged[chunk_uid].scores.bm25_score = result.scores.bm25_score
        else:
            merged[chunk_uid] = RetrievalResponse(
                query=query,
                doc=result.doc,
                scores={"bm25_score": result.scores.bm25_score},
            )

    results = list(merged.values())
    if not results:
        return results

    sim_higher_better = _sim_higher_is_better(index)
    sim_values = [
        (res.scores.sim_score if sim_higher_better else -res.scores.sim_score)
        for res in results
    ]
    bm25_values = [res.scores.bm25_score for res in results]

    min_bm25 = min(bm25_values)
    max_bm25 = max(bm25_values)
    min_sim = min(sim_values)
    max_sim = max(sim_values)

    bm25_order = sorted(range(len(results)), key=lambda i: bm25_values[i], reverse=True)
    sim_order = sorted(range(len(results)), key=lambda i: sim_values[i], reverse=True)
    bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
    sim_rank = {idx: rank + 1 for rank, idx in enumerate(sim_order)}

    for idx, result in enumerate(results):
        if max_bm25 == min_bm25:
            normalized_bm25 = 0.0
        else:
            normalized_bm25 = (bm25_values[idx] - min_bm25) / (max_bm25 - min_bm25)

        if max_sim == min_sim:
            normalized_sim = 0.0
        else:
            normalized_sim = (sim_values[idx] - min_sim) / (max_sim - min_sim)

        result.scores.fusion_score = alpha * normalized_bm25 + (1 - alpha) * normalized_sim
        result.scores.rrf_score = (1 / (k_ + sim_rank[idx])) + (1 / (k_ + bm25_rank[idx]))
    return results
