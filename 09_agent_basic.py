# 09_agent_basic.py
import psycopg2
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import time
import json

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

conn = psycopg2.connect(
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
)
cur = conn.cursor()


# ══════════════════════════════════════════
# Tool ①: vector DB search
# ══════════════════════════════════════════
def search_documents(query: str, top_k: int = 3) -> list[dict]:
    """Search documents in the vector DB"""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    query_embedding = result.embeddings[0].values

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


# ══════════════════════════════════════════
# Tool ②: list categories
# ══════════════════════════════════════════
def list_categories() -> list[dict]:
    """Return the categories in the DB and their document counts"""
    cur.execute("""
        SELECT category, COUNT(*) as count
        FROM documents
        GROUP BY category
        ORDER BY count DESC;
    """)
    rows = cur.fetchall()
    return [{"category": r[0], "count": r[1]} for r in rows]


# ══════════════════════════════════════════
# Tool ③: similarity score statistics
# ══════════════════════════════════════════
def calculate_stats(scores: list[float]) -> dict:
    """Compute statistics for the similarity scores"""
    if not scores:
        return {"error": "No scores given"}
    return {
        "count": len(scores),
        "average": round(sum(scores) / len(scores), 4),
        "max": round(max(scores), 4),
        "min": round(min(scores), 4),
    }


# ══════════════════════════════════════════
# Tool definitions
# ══════════════════════════════════════════
tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_documents",
            description="Search the vector DB for documents related to the user's question."
                        " Use when you need to look up information.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Search query"),
                    "top_k": types.Schema(type=types.Type.INTEGER, description="Number of results. Default 3."),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="list_categories",
            description="Get the list of categories in the DB and their document counts."
                        " Use when you want to check which categories exist.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={},
            ),
        ),
        types.FunctionDeclaration(
            name="calculate_stats",
            description="Take a list of similarity scores and compute statistics such as mean, max and min.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "scores": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.NUMBER),
                        description="List of similarity scores (numbers between 0 and 1)",
                    ),
                },
                required=["scores"],
            ),
        ),
    ]
)


# ══════════════════════════════════════════
# Dispatcher (tool name → function mapping)
# ══════════════════════════════════════════
def dispatch(func_name: str, func_args: dict):
    """Call the actual function for the tool name returned by the LLM"""
    if func_name == "search_documents":
        return search_documents(**func_args)
    elif func_name == "list_categories":
        return list_categories()
    elif func_name == "calculate_stats":
        return calculate_stats(**func_args)
    return {"error": f"unknown function: {func_name}"}


# ══════════════════════════════════════════
# Retry logic
# ══════════════════════════════════════════
def generate_with_retry(contents, tools_obj, max_attempts=5):
    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
                config=types.GenerateContentConfig(tools=[tools_obj]),
            )
        except Exception as e:
            if ("503" in str(e) or "429" in str(e)) and attempt < max_attempts - 1:
                wait = (attempt + 1) * 10
                print(f"Server busy, retrying in {wait}s ({attempt+1}/{max_attempts-1})...")
                time.sleep(wait)
            else:
                raise


# ══════════════════════════════════════════
# Agent main loop
# ══════════════════════════════════════════
def agent(task: str, max_steps: int = 8) -> str:
    """
    Agent that combines multiple tools on its own to complete a task

    ReAct pattern:
      Reasoning → Acting → Observation → Reasoning → ...
    """
    print(f"\nTask: {task}")
    print("=" * 60)

    contents = [types.Content(role="user", parts=[types.Part(text=task)])]

    for step in range(max_steps):
        print(f"\n[Step {step + 1}] Reasoning...")

        response = generate_with_retry(contents, tools)

        candidates = response.candidates
        if not candidates or not candidates[0].content or not candidates[0].content.parts:
            return "(Could not get an answer)"

        part = candidates[0].content.parts[0]

        if part.function_call:
            # Acting: execute the tool
            func_name = part.function_call.name
            func_args = dict(part.function_call.args)
            print(f"  → Acting: {func_name}({func_args})")

            result = dispatch(func_name, func_args)

            # Observation: show the result and add it to the history
            if isinstance(result, list):
                print(f"  → Observation: {len(result)} retrieved")
            else:
                print(f"  → Observation: {result}")

            contents.append(
                types.Content(role="model", parts=[types.Part(function_call=part.function_call)])
            )
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part(
                        function_response=types.FunctionResponse(
                            name=func_name,
                            response={"result": result},
                        )
                    )]
                )
            )

        else:
            # Goal reached → end the loop
            text_parts = [p.text for p in candidates[0].content.parts if hasattr(p, 'text') and p.text]
            print(f"\n[Done] Completed in {step + 1} steps")
            return "\n".join(text_parts) if text_parts else "(Could not get an answer)"

    return "Reached the maximum number of steps."


# ══════════════════════════════════════════
# Run
# ══════════════════════════════════════════

# Task ①: look up categories, then search (chaining multiple tools)
print(agent(
    "First check which categories exist in the DB,"
    " then search the documents in the Python category."
))

# Task ②: search, then compute statistics (chaining 3 tools)
print(agent(
    "Search for documents about machine learning evaluation metrics,"
    " and also compute statistics for the similarity scores of the documents found."
))