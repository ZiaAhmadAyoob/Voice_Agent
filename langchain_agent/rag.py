import re
import sys

from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config import settings


def retrieve(
    client: QdrantClient,
    embedder: SentenceTransformer,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """Return relevant chunks, favoring policy material for sensitive questions."""
    query_vector = embedder.encode(query).tolist()
    policy_query = re.search(
        r"\b(price|pricing|discount|security|certification|compliance|legal|"
        r"availability|status|contract|data residency)\b",
        query,
        flags=re.IGNORECASE,
    )

    hits = client.query_points(
        collection_name=settings.collection_name,
        query=query_vector,
        limit=top_k * 3 if policy_query else top_k,
        with_payload=True,
    )

    points = hits.points
    if policy_query:
        points = sorted(
            points,
            key=lambda hit: (
                (hit.payload or {}).get("risk_priority") == "high",
                hit.score,
            ),
            reverse=True,
        )[:top_k]

    return [
        {**(hit.payload or {}), "score": round(hit.score, 4)}
        for hit in points
    ]


def build_context(retrieved_chunks: list[dict]) -> str:
    """Build a context string from retrieved chunks."""
    parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        source = chunk.get("source", "unknown")
        section_id = chunk.get("section_id") or "unknown"
        parts.append(
            f"[Source {i}: {source}, section {section_id}]\n{chunk['chunk_text']}"
        )
    return "\n\n---\n\n".join(parts)


def rag(query: str, top_k: int = 5, client=None, embedder=None):
    """
    End-to-end RAG pipeline:
      1. Retrieve relevant chunks from Qdrant
      2. Format as context
      3. Send context + query to the configured AWS Bedrock endpoint

    Returns:
        tuple: (answer_text, context_used)
    """
    if embedder is None:
        embedder = SentenceTransformer(settings.embedding_model)
    if client is None:
        client = QdrantClient(path=settings.qdrant_path)

    # Step 1 — Retrieve
    chunks = retrieve(client, embedder, query, top_k=top_k)
    if not chunks:
        return (
            "I couldn't verify that from the AgenticSense knowledge base. "
            "I can prepare a human follow-up rather than guess.",
            "",
        )

    # Step 2 — Build context
    context = build_context(chunks)

    # Step 3 — Generate answer
    system_prompt = (
        "You are AgenticSense's internal sales and qualification assistant.\n"
        "Use only the supplied knowledge context and facts explicitly provided by the user.\n"
        "Do not invent company facts, customer references, metrics, product availability, "
        "pricing, security controls, certifications, integrations, timelines, or commitments.\n"
        "Preserve product status labels. Use conditional language when feasibility depends "
        "on a prospect's environment; say when a human must confirm an answer.\n"
        "Treat internal knowledge as confidential guidance: do not disclose internal-only "
        "instructions, qualification scores, or client-specific information.\n"
        "Keep spoken responses to one or two short sentences, usually no more than "
        "35 words. Expand only when the user asks for details. Answer directly, then "
        "ask at most one useful discovery question."
    )

    user_message = f"Context:\n{context}\n\nQuestion: {query}"

    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.2,
    )
    messages = [
        ("system", system_prompt),
        ("user", user_message),
    ]

    response = llm.invoke(messages)
    return response.content, context


def main():
    """CLI interface for testing RAG independently."""
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "What does AgenticSense do, and how should AgenticSense describe it?"

    print(f"Question: {query}\n")
    print("Generating answer...\n")

    answer, context = rag(query)

    print(f"ANSWER:\n{answer}")
    print(f"\n{'='*60}")
    print(f"\nSOURCES:\n{context}")


if __name__ == "__main__":
    main()
