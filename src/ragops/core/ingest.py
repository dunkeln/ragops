from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
import re

from ragops import logger
from ragops.contracts import DocumentMetadata, SourceType

def _chunk_offsets(text: str, chunks: list[str]) -> list[tuple[int, int]]:
    offsets = []
    cursor = 0
    for chunk in chunks:
        start = text.find(chunk, cursor)
        if start == -1:
            offsets.append((-1, -1))
            continue
        end = start + len(chunk)
        offsets.append((start, end))
        cursor = end
    return offsets

def ingest_pdf(pdf_path: Path, chunk_size=1000, chunk_overlap=150):
    logger.info("ingest_pdf_start", extra={"path": pdf_path.as_posix()})
    loader = PyPDFLoader(pdf_path)
    page_docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def normalize(page: str):
        page = re.sub(r"\s+", " ", page)
        page = page.strip()
        return page


    out = []
    raw_pages = [doc.page_content for doc in page_docs]
    page_starts = []
    cursor = 0
    for raw_page in raw_pages:
        page_starts.append(cursor)
        cursor += len(raw_page)

    for page_num, raw_page in enumerate(raw_pages):
        chunks_raw = splitter.split_text(raw_page)
        offsets = _chunk_offsets(raw_page, chunks_raw)

        for idx, chunk_raw in enumerate(chunks_raw):
            start_char, end_char = offsets[idx]
            if start_char != -1:
                start_char += page_starts[page_num]
                end_char += page_starts[page_num]
            out.append(
                Document(
                    page_content=normalize(chunk_raw),
                    metadata=DocumentMetadata(
                        source=pdf_path.as_posix(),
                        source_type=SourceType.pdf,
                        page_num=page_num,
                        chunk_id=idx,
                        start_char=start_char,
                        end_char=end_char,
                    ).model_dump(),
                )
            )
    
    logger.info(
        "ingest_pdf_done",
        extra={"path": pdf_path.as_posix(), "pages": len(page_docs), "chunks": len(out)},
    )
    return out

def ingest_markdown(md_path: Path, chunk_size=1000, chunk_overlap=150):
    logger.info("ingest_markdown_start", extra={"path": md_path.as_posix()})
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def normalize(text: str):
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        return text

    def strip_frontmatter(text: str):
        return re.sub(r"\A---\s.*?\s---\s", "", text, flags=re.DOTALL)

    content = md_path.read_text(encoding="utf-8")
    content = strip_frontmatter(content)
    chunks_raw = splitter.split_text(content)
    offsets = _chunk_offsets(content, chunks_raw)

    out = []
    for idx, chunk_raw in enumerate(chunks_raw):
        start_char, end_char = offsets[idx]
        out.append(
            Document(
                page_content=normalize(chunk_raw),
                metadata=DocumentMetadata(
                    source=md_path.as_posix(),
                    source_type=SourceType.markdown,
                    page_num=-1,
                    chunk_id=idx,
                    start_char=start_char,
                    end_char=end_char,
                ).model_dump(),
            )
        )
    logger.info(
        "ingest_markdown_done",
        extra={"path": md_path.as_posix(), "chunks": len(out)},
    )
    return out

def route_ingestion(file_path: Path, chunks=1000, overlap=150):
    if not file_path.is_file():
        return []

    suffix = file_path.suffix.lower()

    match suffix:
        case ".pdf":
            return ingest_pdf(file_path, chunks, overlap)
        case ".md" | ".markdown":
            return ingest_markdown(file_path, chunks, overlap)
        case _:
            logger.info(
                "ingest_skipped",
                extra={"path": file_path.as_posix(), "suffix": suffix},
            )
            return []

def ingest_path(path: Path, chunks=1000, overlap=150):
    if not path.exists():
        raise FileNotFoundError(f"Path doesn't exist {path.as_posix()}")
    
    logger.info("ingest_path_start", extra={"path": path.as_posix()})
    docs = []
    for file_path in path.rglob("*"):
        docs.extend(route_ingestion(file_path, chunks, overlap))
    logger.info(
        "ingest_path_done",
        extra={"path": path.as_posix(), "documents": len(docs)},
    )
    return docs
