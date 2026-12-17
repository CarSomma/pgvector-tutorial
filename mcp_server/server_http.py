# mcp_server/server_http.py
import psycopg2
from google import genai
from google.genai import types as genai_types
from fastmcp import FastMCP
from dotenv import load_dotenv
import os

load_dotenv()

# ── Initialize the FastMCP server ────────────────────────────
# Exactly the same initialization as stdio — only how it is started differs
mcp = FastMCP(
    name="pgvector-search-http",
    instructions="A document search server using pgvector (HTTP mode)."
                 " It can search documents about machine learning, Python and the cloud."
)

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

conn = psycopg2.connect(
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
)
cur = conn.cursor()


def get_embedding(text: str) -> list[float]:
    result = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=genai_types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    return result.embeddings[0].values


@mcp.tool
def search_documents(query: str, top_k: int = 3) -> list[dict]:
    """
    Search documents in all categories for those relevant to the query.

    Args:
        query: search query
        top_k: number of documents to retrieve (default: 3)

    Returns:
        List of title, content, category and similarity score
    """
    query_embedding = get_embedding(query)
    cur.execute("""
        SELECT title, body, category,
               1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, (query_embedding, query_embedding, top_k))
    rows = cur.fetchall()
    return [
        {"title": r[0], "body": r[1], "category": r[2], "similarity": round(r[3], 4)}
        for r in rows
    ]


@mcp.tool
def search_by_category(query: str, category: str, top_k: int = 3) -> list[dict]:
    """
    Search documents in a specific category only.

    Args:
        query: search query
        category: category name (ML / Python / Cloud)
        top_k: number of documents to retrieve (default: 3)

    Returns:
        List of title, content, category and similarity score
    """
    query_embedding = get_embedding(query)
    cur.execute("""
        SELECT title, body, category,
               1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        WHERE category = %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, (query_embedding, category, query_embedding, top_k))
    rows = cur.fetchall()
    return [
        {"title": r[0], "body": r[1], "category": r[2], "similarity": round(r[3], 4)}
        for r in rows
    ]


@mcp.tool
def list_categories() -> list[dict]:
    """
    Return the list of categories in the DB and their document counts.

    Returns:
        List of category names and document counts
    """
    cur.execute("""
        SELECT category, COUNT(*) as count
        FROM documents
        GROUP BY category
        ORDER BY count DESC;
    """)
    rows = cur.fetchall()
    return [{"category": r[0], "count": r[1]} for r in rows]


@mcp.resource("db://categories")
def get_categories_resource() -> str:
    cur.execute("""
        SELECT category, COUNT(*) as count
        FROM documents
        GROUP BY category
        ORDER BY count DESC;
    """)
    rows = cur.fetchall()
    lines = [f"- {r[0]}: {r[1]} documents" for r in rows]
    return "Available categories:\n" + "\n".join(lines)


# ── Start in HTTP mode ────────────────────────────────────────
# This is the only difference from stdio mode
if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",  # Use HTTP mode
        host="0.0.0.0",               # Listen on all interfaces (use 127.0.0.1 for local only)
        port=8000,                    # Port number
    )