# 06_tool_basic.py
import psycopg2
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import json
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


# ── Actual functions (executed when the LLM requests a call) ─────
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
        SELECT title, body,
               1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, (query_embedding, query_embedding, top_k))

    rows = cur.fetchall()
    return [
        {"title": r[0], "body": r[1], "similarity": round(r[2], 4)}
        for r in rows
    ]


# ── Tool definitions (tell the LLM "these functions exist") ────────
search_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_documents",          # Function name (must match the actual function name)
            description="Tool that must always be called to answer the user's question."
                        " Even if you can answer from your own knowledge, always search with this tool before answering.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Search query. Pass the user's question as is.",
                    ),
                    "top_k": types.Schema(
                        type=types.Type.INTEGER,
                        description="Number of documents to retrieve. Default is 3.",
                    ),
                },
                required=["query"],           # query is required, top_k is optional
            ),
        )
    ]
)


# ── Tool Use main logic ─────────────────────────────────────────
def ask_with_tool(question: str) -> str:
    print(f"\nQuestion: {question}")
    print("-" * 40)

    # Step 1: pass the question and tool definitions to the LLM
    # Retry logic (up to 3 times)
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=question,
                config=types.GenerateContentConfig(
                    tools=[search_tool],
                    system_instruction="Before answering, always search using the search_documents tool.",
                ),
            )
            break  # Exit the loop on success
        except Exception as e:
            if "503" in str(e) and attempt < 2:
                print(f"Server busy, retrying in {(attempt+1)*5}s...")
                time.sleep((attempt + 1) * 5)
            else:
                raise  # Raise an error after 3 failures

    # Step 2: check whether the LLM is requesting a tool call

    candidates = response.candidates
    if not candidates or not candidates[0].content or not candidates[0].content.parts:
        return "(No answer from the LLM)"
    part = candidates[0].content.parts[0]

    if part.function_call:
        # The LLM requested a tool call
        func_name = part.function_call.name
        func_args = dict(part.function_call.args)
        print(f"LLM requested a tool: {func_name}({func_args})")

        # Step 3: actually execute the function
        if func_name == "search_documents":
            search_result = search_documents(**func_args)
            print(f"Search results: {len(search_result)} retrieved")

        # Step 4: feed the search results back to the LLM to generate the final answer
        final_response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Content(role="user", parts=[types.Part(text=question)]),
                types.Content(role="model", parts=[types.Part(function_call=part.function_call)]),
                types.Content(
                    role="user",
                    parts=[types.Part(
                        function_response=types.FunctionResponse(
                            name=func_name,
                            response={"result": search_result},
                        )
                    )]
                ),
            ],
            config=types.GenerateContentConfig(tools=[search_tool]),
        )
        return final_response.text

    else:
        # The LLM decided no tool is needed (answer directly)
        print("The LLM decided no tool is needed")
        return part.text


# ── Run ─────────────────────────────────────────────────────────
# Question that needs a tool (should search the DB)
print(ask_with_tool("Please explain how to calculate the F1 score"))

# Question that needs no tool (the LLM should answer directly)
print(ask_with_tool("What day of the week is it today?"))