# backend/services/qa.py
import logging
from typing import Literal, List
from models.clients import qwen_client, oss120_client
from .milvus_client import search_similar

logger = logging.getLogger("qa")
logger.setLevel(logging.INFO)

SYSTEM_RAG = (
    "You are a helpful assistant. Answer ONLY using the provided context. "
    "If the context is insufficient to answer the question, respond: "
    "'I don't know based on the documents provided.' and do not hallucinate."
)


def rag_answer(query: str, target_lang: str = "English", prefer: Literal["qwen", "oss120"] = "qwen") -> str:
    """
    Retrieve relevant chunks from Milvus and ask the chosen LLM to answer using only that context.
    """
    if not query or not query.strip():
        return "Please provide a question."

    ctx = search_similar(query, top_k=6)
    if not ctx:
        logger.info("No context found for query: %s", query)
        return "I don't know based on the documents provided."

    # Build the context block
    context_text = "\n\n".join([f"[Chunk {c.get('chunk_id')}] {c.get('text')}" for c in ctx])

    # select client
    client = qwen_client if prefer == "qwen" else oss120_client

    prompt = (
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION: {query}\n\n"
        f"Answer in {target_lang}. If the context does not contain enough information, say "
        "'I don't know based on the documents provided.' Do not invent facts."
    )

    messages = [
        {"role": "system", "content": SYSTEM_RAG},
        {"role": "user", "content": prompt},
    ]

    try:
        answer = client.chat(messages, temperature=0.2, max_tokens=1024)
        return answer
    except Exception:
        logger.exception("LLM failed while answering.")
        return "An error occurred while producing an answer."
