# mcp_server/server.py
import psycopg2
from google import genai
from google.genai import types as genai_types
from fastmcp import FastMCP
from dotenv import load_dotenv
import os

load_dotenv()

# ── Initialize the FastMCP server ────────────────────────────
# With Tool Use it was client = genai.Client(...), but
# In MCP, mcp = FastMCP(...) is the server's entry point
mcp = FastMCP(
    name="pgvector-search",          # Server name (shown in Claude Desktop)
    instructions="A document search server using pgvector."
                 " It can search documents about machine learning, Python and the cloud."
)

# ── Initialize DB and Gemini ──────────────────────────────────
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
    """Convert text into an embedding vector"""
    result = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=genai_types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    return result.embeddings[0].values


# ══════════════════════════════════════════
# Tool definitions (registered with the @mcp.tool decorator)
# With Tool Use we wrote types.FunctionDeclaration(...) by hand, but
# In MCP this is generated automatically from just the @mcp.tool decorator and type hints
# ══════════════════════════════════════════

@mcp.tool
def search_documents(query: str, top_k: int = 3) -> list[dict]:
    """
    Search documents in all categories for those relevant to the query.
    Use when the category is unknown or the question spans categories.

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
        {
            "title": r[0],
            "body": r[1],
            "category": r[2],
            "similarity": round(r[3], 4)
        }
        for r in rows
    ]


@mcp.tool
def search_by_category(query: str, category: str, top_k: int = 3) -> list[dict]:
    """
    Search documents in a specific category only.
    Use for questions that clearly name a category such as ML, Python or Cloud.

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
        {
            "title": r[0],
            "body": r[1],
            "category": r[2],
            "similarity": round(r[3], 4)
        }
        for r in rows
    ]


@mcp.tool
def list_categories() -> list[dict]:
    """
    Return the list of categories in the DB and their document counts.
    Use when you want to check which categories exist.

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


# ══════════════════════════════════════════
# Resource definitions (registered with the @mcp.resource decorator)
# A Resource is not a tool but "data the LLM can read"
# Expose static information such as the document list as a Resource
# ══════════════════════════════════════════

@mcp.resource("db://categories")
def get_categories_resource() -> str:
    """Expose the DB's category list as a Resource (read-only data)"""
    cur.execute("""
        SELECT category, COUNT(*) as count
        FROM documents
        GROUP BY category
        ORDER BY count DESC;
    """)
    rows = cur.fetchall()
    lines = [f"- {r[0]}: {r[1]} documents" for r in rows]
    return "Available categories:\n" + "\n".join(lines)


# ══════════════════════════════════════════
# Prompt definitions (registered with the @mcp.prompt decorator)
# Define reusable prompt templates
# Register boilerplate prompts so users don't have to write them every time
# ══════════════════════════════════════════

@mcp.prompt
def search_prompt(topic: str) -> str:
    """Generate a search prompt for the given topic"""
    return f"""Search the documents on the topic below and summarize them clearly.

Topic: {topic}

Steps:
1. First check the categories with list_categories
2. If there is a relevant category, narrow the search with search_by_category
3. Otherwise run a full search with search_documents
4. Generate the answer from the search results"""


# ── Start the server ──────────────────────────────────────────
if __name__ == "__main__":
    # stdio mode: the standard way, launched by Claude Desktop or an MCP client
    mcp.run()