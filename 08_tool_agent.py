# 08_tool_agent.py
import psycopg2
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import time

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

def generate_with_retry(contents, tools_obj, max_attempts=5):
    """generate_content wrapper that retries automatically on 503/429 errors"""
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


def search_documents(query: str, top_k: int = 3) -> list[dict]:
    query_embedding = get_query_embedding(query)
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


def search_by_category(query: str, category: str, top_k: int = 3) -> list[dict]:
    query_embedding = get_query_embedding(query)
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


tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_documents",
            description="Search all categories of documents for relevant information.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Search query"),
                    "top_k": types.Schema(type=types.Type.INTEGER, description="Number of results"),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_by_category",
            description="Search only the documents in a specific category (ML, Python, Cloud).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Search query"),
                    "category": types.Schema(type=types.Type.STRING, description="Category name"),
                    "top_k": types.Schema(type=types.Type.INTEGER, description="Number of results"),
                },
                required=["query", "category"],
            ),
        ),
    ]
)


def dispatch(func_name: str, func_args: dict):
    if func_name == "search_documents":
        return search_documents(**func_args)
    elif func_name == "search_by_category":
        return search_by_category(**func_args)
    return {"error": f"unknown function: {func_name}"}


def agent(question: str, max_steps: int = 5) -> str:
    """
    The LLM keeps calling tools on its own
    and loops until it produces a final answer.
    max_steps prevents an infinite loop.
    """
    print(f"\nQuestion: {question}")
    print("=" * 50)

    # Accumulate the conversation history
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]

    for step in range(max_steps):
        print(f"\n[Step {step + 1}]")

        response = generate_with_retry(contents, tools)

        candidates = response.candidates
        if not candidates or not candidates[0].content or not candidates[0].content.parts:
            return "(Could not get an answer)"

        part = candidates[0].content.parts[0]

        if part.function_call:
            # Tool call requested → execute it and add to the conversation history
            func_name = part.function_call.name
            func_args = dict(part.function_call.args)
            print(f"Tool call: {func_name}({func_args})")

            result = dispatch(func_name, func_args)
            print(f"Results: {len(result)} retrieved")

            # Add the model's tool request to the history
            contents.append(
                types.Content(role="model", parts=[types.Part(function_call=part.function_call)])
            )
            # Add the tool results to the history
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
            # Got a text answer → end the loop
            text_parts = [p.text for p in candidates[0].content.parts if hasattr(p, 'text') and p.text]
            print(f"\nFinal answer (completed in {step + 1} steps):")
            return "\n".join(text_parts) if text_parts else "(Could not get an answer)"

    return "Reached the maximum number of steps."


# ── Run ─────────────────────────────────────────────────────────
answer = agent(
    "Tell me how to evaluate machine learning models."
    " First search everything, then look into the ML category in detail too."
)
print(answer)