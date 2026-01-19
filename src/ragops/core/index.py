from __future__ import annotations

from pathlib import Path
from typing import List
import os

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from ragops import logger, load_env

load_env()

def build_index(docs: List[Document], out_dir: Path):
    embed = OpenAIEmbeddings(model="text-embedding-3-small", api_key=os.environ.get("OPENAI_API_KEY"))
    index = FAISS.from_documents(docs, embed)
    index.save_local(out_dir)
    return index

def load_index(out_dir: Path):
    embed = OpenAIEmbeddings(model="text-embedding-3-small", api_key=os.environ.get("OPENAI_API_KEY"))
    index = FAISS.load_local(out_dir, embed, allow_dangerous_deserialization=True)
    return index