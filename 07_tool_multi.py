# 07_tool_multi.py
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


# ── Actual functions ──────────────────────────────────────────
def search_documents(query: str, top_k: int = 3) -> list[dict]:
    """Search across all categories"""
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
    """Search within a specific category"""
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


# ── Tool definitions (2) ──────────────────────────────────────
tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_documents",
            description="Search all categories for questions spanning several categories or when the category is unknown."
                        " Always use this for questions covering several fields, such as \"compare ML and Cloud\".",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Search query",
                    ),
                    "top_k": types.Schema(
                        type=types.Type.INTEGER,
                        description="Number of results",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_by_category",
            description="Use only for questions clearly limited to one category: ML, Python or Cloud.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Search query",
                    ),
                    "category": types.Schema(
                        type=types.Type.STRING,
                        description="Category name. One of ML / Python / Cloud.",
                    ),
                    "top_k": types.Schema(
                        type=types.Type.INTEGER,
                        description="Number of results",
                    ),
                },
                required=["query", "category"],
            ),
        ),
    ]
)

# ── Dispatcher that executes tool calls ───────────────────────────
def dispatch(func_name: str, func_args: dict):
    """Call the actual function matching the function name"""
    if func_name == "search_documents":
        return search_documents(**func_args)
    elif func_name == "search_by_category":
        return search_by_category(**func_args)
    return {"error": f"unknown function: {func_name}"}

def generate_with_retry(contents, tools_list, max_attempts=5):
    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                # model="gemini-2.0-flash",  # changed 2.5-flash → 2.0-flash
                model="gemini-2.5-flash-lite",  # Try the lightweight version
                contents=contents,
                config=types.GenerateContentConfig(tools=tools_list),
            )
        except Exception as e:
            if "503" in str(e) and attempt < max_attempts - 1:
                wait = (attempt + 1) * 10  # Increase to 10s, 20s, 30s
                print(f"Server busy, retrying in {wait}s ({attempt+1}/{max_attempts-1})...")
                time.sleep(wait)
            else:
                raise

def ask_with_tools(question: str) -> str:
    print(f"\nQuestion: {question}")
    print("-" * 40)

    response = generate_with_retry(question, [tools])

    candidates = response.candidates
    if not candidates or not candidates[0].content or not candidates[0].content.parts:
        return "(No answer from the LLM)"

    part = candidates[0].content.parts[0]

    if part.function_call:
        func_name = part.function_call.name
        func_args = dict(part.function_call.args)
        print(f"Tool chosen by the LLM: {func_name}({func_args})")

        result = dispatch(func_name, func_args)
        print(f"Results: {len(result)} retrieved")

        final_response = generate_with_retry(
            contents=[
                types.Content(role="user", parts=[types.Part(text=question)]),
                types.Content(role="model", parts=[types.Part(function_call=part.function_call)]),
                types.Content(
                    role="user",
                    parts=[types.Part(
                        function_response=types.FunctionResponse(
                            name=func_name,
                            response={"result": result},
                        )
                    )]
                ),
            ],
            tools_list=[tools],
        )

        # Added null checks for candidates and parts
        final_candidates = final_response.candidates
        if not final_candidates or not final_candidates[0].content or not final_candidates[0].content.parts:
            return "(Could not get an answer)"


        final_parts = final_candidates[0].content.parts

        # If there is a function_call, keep executing
        for p in final_parts:
            if p.function_call:
                func_name2 = p.function_call.name
                func_args2 = dict(p.function_call.args)
                print(f"Additional tool call: {func_name2}({func_args2})")
                result2 = dispatch(func_name2, func_args2)
                print(f"Results: {len(result2)} retrieved")
                # Generate the final answer from the 2nd result
                # (Omitted: left to the loop in 08_tool_agent.py)

        text_parts = [p.text for p in final_parts if hasattr(p, 'text') and p.text]
        if text_parts:
            return "\n".join(text_parts)
        else:
            return "(This question needs multiple steps → try it with 08_tool_agent.py)"

        # final_parts = final_candidates[0].content.parts
        # # Debug: inspect the contents of parts
        # for i, p in enumerate(final_parts):
        #     print(f"part[{i}]: type={type(p)}, has_text={hasattr(p, 'text')}, text={getattr(p, 'text', None)}")
        
        # text_parts = [p.text for p in final_parts if hasattr(p, 'text') and p.text]
        # if text_parts:
        #     return "\n".join(text_parts)
        # else:
        #     return "(Could not get an answer)"

    else:
        return part.text

# ── Run ─────────────────────────────────────────────────────────
# Should use a full search
print(ask_with_tools("Tell me about AWS cost optimization"))

# Should use the category filter
print(ask_with_tools("Tell me about data science in Python from the ML field"))