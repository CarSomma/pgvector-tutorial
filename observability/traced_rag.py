# observability/traced_rag.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2
from google import genai
from google.genai import types
from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse import get_client, observe
langfuse = get_client()
import time

load_dotenv()

# ── Initialize the Langfuse client ────────────────────────────
langfuse = Langfuse()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

conn = psycopg2.connect(
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
)
cur = conn.cursor()


# ── Record traces with the @observe() decorator ───────────────
# Function runtime and inputs/outputs are sent to Langfuse automatically

@observe()  # ← this alone is enough to trace it
def get_embedding(text: str) -> list[float]:
    """Trace embedding generation"""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    return result.embeddings[0].values


@observe()  # ← trace the vector DB search too
def search_documents(query: str, top_k: int = 3) -> list[dict]:
    """Trace the vector DB search"""
    query_embedding = get_embedding(query)
    cur.execute("""
        SELECT title, body,
               1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, (query_embedding, query_embedding, top_k))
    rows = cur.fetchall()
    results = [
        {"title": r[0], "body": r[1], "similarity": round(r[2], 4)}
        for r in rows
    ]

    # Add metadata to the trace
    langfuse.update_current_observation(
        metadata={"retrieved_count": len(results), "top_similarity": results[0]["similarity"] if results else 0}
    )
    return results


@observe(name="llm_generate")  # ← trace with an explicit name
def generate_answer(question: str, context: str) -> str:
    """Trace LLM answer generation"""
    prompt = f"""Answer the question using the documents below.

# Reference documents
{context}

# Question
{question}

# Answer (concise, based on the reference documents)"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


@observe(name="rag_pipeline")  # ← trace the whole RAG pipeline
def rag_answer(question: str) -> str:
    """
    Trace the whole RAG pipeline
    The Langfuse dashboard shows:
    - rag_pipeline (overall)
      ├── search_documents (vector DB search)
      │   └── get_embedding (embedding generation)
      └── llm_generate (LLM answer generation)
    """
    # Record the user's question in the trace
    langfuse.update_current_trace(
        name="rag_pipeline",
        input=question,
        tags=["rag", "production"],
    )

    # Step 1: document search
    docs = search_documents(question, top_k=3)

    # Step 2: format the context
    context = "\n\n".join([f"【{d['title']}】\n{d['body']}" for d in docs])

    # Step 3: generate the LLM answer
    answer = generate_answer(question, context)

    # Record the final answer in the trace
    langfuse.update_current_trace(output=answer)
    return answer


# ── Run ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    questions = [
        "How is the F1 score calculated?",
        "How can I optimize AWS costs?",
        "How do I handle missing values in Pandas?",
    ]

    for question in questions:
        print(f"\nQuestion: {question}")
        answer = rag_answer(question)
        print(f"Answer: {answer[:100]}...")
        time.sleep(3)  # Rate-limit workaround

    # Send traces to Langfuse (flush the async buffer)
    langfuse.flush()
    print("\nSent traces to Langfuse")
    print("Check the dashboard at https://cloud.langfuse.com")