# src/components/llm.py
from __future__ import annotations

import os
from typing import List, Optional

from dotenv import load_dotenv

from langchain.schema import Document
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import EmbeddingsFilter

# ✅ Correct core interfaces (LangChain 0.2+)
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import (
    CallbackManagerForRetrieverRun,
    AsyncCallbackManagerForRetrieverRun,
)
from langchain_core.pydantic_v1 import PrivateAttr  # <-- for Pydantic private attrs

from langchain_groq import ChatGroq

from src.common.logger import get_logger
from src.common.custom_exception import CustomException
from src.components.vector import load_existing_docsearch

# Your prompt.py only exports `prompt`
from src.components.prompt import prompt


# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------

load_dotenv()
logger = get_logger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise CustomException("GROQ_API_KEY not found in environment.")
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.2,
    top_p=0.9,
    max_tokens=512,  # cap completion
)


# ---------------------------------------------------------------------
# Helpers to keep tokens small
# ---------------------------------------------------------------------

def _trim(text: str, max_chars: int = 900) -> str:
    """Hard-trim long chunks to bound tokens."""
    if not text:
        return ""
    return text if len(text) <= max_chars else text[:max_chars] + " …"

def _safe(meta: dict, key: str, default: str = "—") -> str:
    v = (meta or {}).get(key)
    return default if v is None or v == "" else v

def normalize_and_trim_docs(docs: List[Document]) -> List[Document]:
    """Minimal stable metadata + hard trim content."""
    out: List[Document] = []
    for i, d in enumerate(docs, start=1):
        m = dict(d.metadata or {})
        m.setdefault("doc_id", str(m.get("doc_id", i)))
        m.setdefault("title", _safe(m, "title", "Untitled"))
        m.setdefault("source", _safe(m, "source", "—"))
        out.append(Document(page_content=_trim(d.page_content, 900), metadata=m))
    return out


class NormalizingRetriever(BaseRetriever):
    """
    Wrap any retriever so returned docs are trimmed & metadata-stable.
    Uses Pydantic PrivateAttr to store internal state (fixes attribute error).
    """
    _base: BaseRetriever = PrivateAttr()
    _normalizer = PrivateAttr()

    def __init__(self, base_retriever: BaseRetriever, normalizer=normalize_and_trim_docs, **data):
        super().__init__(**data)
        self._base = base_retriever
        self._normalizer = normalizer

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        docs = self._base.get_relevant_documents(query)
        return self._normalizer(docs)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[AsyncCallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        docs = await self._base.aget_relevant_documents(query)
        return self._normalizer(docs)


# ---------------------------------------------------------------------
# Vector retriever (Pinecone) + compression + small-k
# ---------------------------------------------------------------------

# Load Pinecone-backed vector store
docsearch = load_existing_docsearch("test-txt-chatbot1")

# Keep final k very small; use MMR to reduce redundancy
K_FINAL = 4
vector_retriever = docsearch.as_retriever(
    search_type="mmr",
    search_kwargs={"k": K_FINAL, "fetch_k": 20, "lambda_mult": 0.35},
)

# Cheap embeddings filter to drop low-similarity sentences inside chunks
embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
compressor = EmbeddingsFilter(embeddings=embed, similarity_threshold=0.42)

compressed_retriever = ContextualCompressionRetriever(
    base_retriever=vector_retriever,
    base_compressor=compressor,
)

# Wrap with normalizer so every doc hitting the chain is trimmed & stable
normalized_retriever = NormalizingRetriever(compressed_retriever)


# ---------------------------------------------------------------------
# Chains
# ---------------------------------------------------------------------

# Your prompt already expects {input} and {context}
question_answer_chain = create_stuff_documents_chain(
    llm=llm,
    prompt=prompt,
)

rag_chain = create_retrieval_chain(normalized_retriever, question_answer_chain)

__all__ = ["llm", "rag_chain", "normalized_retriever"]
