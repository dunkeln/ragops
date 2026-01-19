from pathlib import Path
import polars as pl
import sys

ROOT = Path(__file__).resolve().parents[2]

from ragops.core.ingest import ingest_path
from ragops.core.index import build_index, load_index
from ragops.core.retrieve import merged_retrieve


if __name__ == "__main__":
    out_path = Path(ROOT / "src/ragops/core/out")
    docs = ingest_path(Path(ROOT / "src/ragops/core/sample"))
    build_index(docs, out_path)
    index = load_index(out_path)
    results = merged_retrieve(index, "what is AWS?", k=10)

    df = pl.json_normalize([r.model_dump() for r in results])
    print(df)
