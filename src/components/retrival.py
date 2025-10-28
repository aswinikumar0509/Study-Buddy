import numpy as np
from typing import Tuple, List, Dict
from sklearn.metrics.pairwise import cosine_similarity
# ⚠️ Use community import for HF embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.memory import ConversationBufferMemory

from src.common.logger import get_logger
from src.components.llm import rag_chain  # we only need the chain; it already has the retriever wired in

logger = get_logger(__name__)


def retrieve_and_score_query(
    query: str,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 5,
    memory: ConversationBufferMemory = None
) -> Tuple[str, float, float, List[Dict[str, str]]]:
    """
    Executes a RAG query and returns:
      final_output (answer + sources text), similarity, faithfulness, sources_list
    Notes:
      - rag_chain is a RetrievalChain; pass ONLY {"input": query}
      - Retrieved docs are available in response["context"] (List[Document])
    """
    try:
        logger.info(f"🔍 Query: {query}")
        embedding = HuggingFaceEmbeddings(model_name=embedding_model_name)

        # ---- 1) Call the RetrievalChain (it handles retrieval + stuffing internally) ----
        response = rag_chain.invoke({"input": query})

        # Expected keys: "answer" (str), "context" (List[Document])
        answer = (response.get("answer") or "").strip()
        if not answer:
            answer = "⚠️ No clear answer could be generated from the retrieved documents."

        retrieved_docs: List[Document] = response.get("context") or []
        if not retrieved_docs:
            # Fallback message if the chain returned no docs
            return "❗ No relevant documents found.", 0.0, 0.0, []

        # ---- 2) Build sources & readable context (top_k) ----
        sources: List[Dict[str, str]] = []
        context_docs = retrieved_docs[:top_k]

        for doc in context_docs:
            meta = doc.metadata or {}
            source = meta.get("source", "unknown")
            page = meta.get("page", "N/A")
            excerpt = (doc.page_content or "").strip().replace("\n", " ")
            sources.append({
                "source": source,
                "page": page,
                "excerpt": excerpt[:1000],
            })

        # ---- 3) Embedding-based scoring (similarity & faithfulness) ----
        query_emb = embedding.embed_query(query)
        answer_emb = embedding.embed_query(answer)
        context_embs = embedding.embed_documents([d.page_content for d in context_docs])
        avg_context_emb = np.mean(context_embs, axis=0) if len(context_embs) > 0 else np.zeros_like(answer_emb)

        similarity = float(cosine_similarity([query_emb], [answer_emb])[0][0])
        faithfulness = float(cosine_similarity([avg_context_emb], [answer_emb])[0][0])

        logger.info(f"✅ Similarity (query ↔ answer): {similarity:.4f}")
        logger.info(f"✅ Faithfulness (context ↔ answer): {faithfulness:.4f}")

        # ---- 4) Update memory (optional) ----
        if memory:
            memory.chat_memory.add_user_message(query)
            memory.chat_memory.add_ai_message(answer)
            # Save sources as a compact note (string) to avoid object serialization issues
            memory.chat_memory.add_ai_message(f"SOURCES: {[(s['source'], s['page']) for s in sources]}")

        # ---- 5) Pretty sources block ----
        sources_text = "\n\n📚 **Sources Referenced:**\n"
        for s in sources:
            src = s["source"]
            # clickable if http(s) or *.pdf path
            clickable = f"[{src}]({src})" if (isinstance(src, str) and (src.startswith("http") or src.endswith(".pdf"))) else f"`{src}`"
            sources_text += f"- 📄 {clickable} (Page {s['page']}): {s['excerpt']}...\n"

        final_output = f"{answer}\n\n{sources_text.strip()}"
        return final_output, similarity, faithfulness, sources

    except Exception as e:
        logger.error(f"❌ Retrieval failed: {e}")
        raise e
