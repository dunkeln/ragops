from enum import Enum

from pydantic import BaseModel, Field, computed_field
from ulid import ULID
from langchain_core.documents import Document

class SourceType(str, Enum):
    pdf = "pdf"
    markdown = "markdown"
    image = "image"
    misc = "misc"
    docs = "docs"


class DocumentMetadata(BaseModel, frozen=True):
    source: str = Field(description="source document", default_factory=lambda: "N/A")
    source_type: SourceType = Field(
        description="source document type", default_factory=lambda: SourceType.misc
    )
    page_num: int = Field(description="page number", default_factory=lambda: -1)
    chunk_id: int = Field(description="chunk index", default_factory=lambda: -1)
    start_char: int = Field(description="chunk start char offset", default_factory=lambda: -1)
    end_char: int = Field(description="chunk end char offset", default_factory=lambda: -1)

    @computed_field
    @property
    def chunk_uid(self) -> str:
        return f"{self.source}:{self.page_num}:{self.chunk_id}"

class Scores(BaseModel):
    sim_score: float = Field(description="similarity score", default_factory=lambda: 0.0)
    bm25_score:  float = Field(description="recall", default_factory=lambda: 0.0)
    fusion_score: float = Field(description="weighted fusion of normalized bm25 and cosine scores", default_factory=lambda: 0.0)
    rrf_score: float = Field(description="Reciprocal Rank Fusion", default_factory=lambda: 0.0)

class GoldenQ(BaseModel):
    q_id: str = Field(description="unique query id", default_factory=lambda: str(ULID()))
    query: str = Field(description="query")
    source: str = Field(description="source document", default_factory=lambda: "N/A")
    page_num: int = Field(description="page number", default_factory=lambda: -1)


class RetrievalResponse(BaseModel):
    query: str = Field(description="query", default_factory=lambda: "N/A")
    doc: Document
    scores: Scores


class EvalItem(BaseModel):
    query: str = Field(description="generated query")
    quote: str = Field(description="evidence quote from the document")
    source: str = Field(description="source document", default_factory=lambda: "N/A")
    chunk_uid: str = Field(description="chunk identifier", default_factory=lambda: "N/A")


class EvalGen(BaseModel):
    query: str = Field(description="generated query")
    quote: str = Field(
        description="verbatim evidence quote",
        min_length=20,
        max_length=300,
    )


class EvalResult(BaseModel):
    item: EvalItem
    hit: bool = Field(description="quote found in retrieved results", default_factory=lambda: False)
    matched_chunk_uid: str = Field(description="matched chunk id", default_factory=lambda: "N/A")
    matched_rank: int = Field(description="rank of matched chunk", default_factory=lambda: -1)
    recall_at_k: float = Field(description="per-query recall@k", default_factory=lambda: 0.0)
    mrr: float = Field(description="per-query MRR", default_factory=lambda: 0.0)
    hit_at_k: float = Field(description="per-query hit@k", default_factory=lambda: 0.0)
    retrievals: list[RetrievalResponse] = Field(description="retrieval results", default_factory=list)


class RagasSample(BaseModel):
    question: str = Field(description="evaluation question")
    answer: str = Field(description="generated answer")
    ground_truth: str = Field(description="ground truth answer")
    contexts: list[str] = Field(description="retrieved contexts", default_factory=list)
    source: str = Field(description="source document", default_factory=lambda: "N/A")
    chunk_uid: str = Field(description="chunk identifier", default_factory=lambda: "N/A")


class RagasScore(BaseModel):
    sample: RagasSample
    metrics: dict[str, float] = Field(
        description="per-sample ragas metrics", default_factory=dict
    )


class RagasSummary(BaseModel):
    metrics: dict[str, float] = Field(
        description="aggregate ragas metrics", default_factory=dict
    )
    samples: list[RagasScore] = Field(
        description="per-sample ragas metrics", default_factory=list
    )


class HarnessResult(BaseModel):
    eval_items: list[EvalItem]
    eval_results: list[EvalResult]
    ragas: RagasSummary | None = Field(
        description="ragas benchmark summary", default_factory=lambda: None
    )
    hit_at_k: float = Field(description="hit@k", default_factory=lambda: 0.0)
    mrr: float = Field(description="mean reciprocal rank", default_factory=lambda: 0.0)
    hits: int = Field(description="number of hits", default_factory=lambda: 0)
    total: int = Field(description="number of eval items", default_factory=lambda: 0)
