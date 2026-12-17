# 04_search.py
import psycopg2
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options={"api_version": "v1"})

conn = psycopg2.connect(
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
)
cur = conn.cursor()


def get_query_embedding(text: str) -> list[float]:
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    return result.embeddings[0].values

def search(query: str, top_k: int = 3) -> list[dict]:
    """Return the documents semantically closest to the query"""

    # Embed the query
    query_embedding = get_query_embedding(query)

    # <=> operator = cosine distance (closer to 0 = more similar)
    # 1 - cosine distance = cosine similarity (closer to 1 = more similar)
    cur.execute("""
        SELECT
            id,
            title,
            category,
            1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, (query_embedding, query_embedding, top_k))

    rows = cur.fetchall()
    return [
        {"id": r[0], "title": r[1], "category": r[2], "similarity": round(r[3], 4)}
        for r in rows
    ]


# Run a search (basic)
results = search("How to measure the accuracy of a machine learning model", top_k=3)
for r in results:
    print(f"[{r['similarity']:.4f}] {r['title']} ({r['category']})")


def search_with_filter(query: str, category: str = None, top_k: int = 3) -> list[dict]:
    query_embedding = get_query_embedding(query)
    where_clause = "WHERE 1=1"
    params = [query_embedding, query_embedding]  # ← two embeddings first
    if category:
        where_clause += " AND category = %s"
        params = [query_embedding, category, query_embedding]  # ← category goes between the embeddings
    params.append(top_k)
    cur.execute(f"""
        SELECT
            id,
            title,
            category,
            1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        {where_clause}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, params)
    rows = cur.fetchall()
    return [
        {"id": r[0], "title": r[1], "category": r[2], "similarity": round(r[3], 4)}
        for r in rows
    ]


# Search only the ML category (with filter)
results = search_with_filter("I want to evaluate a model in Python", category="ML", top_k=3)
for r in results:
    print(f"[{r['similarity']:.4f}] {r['title']} ({r['category']})")