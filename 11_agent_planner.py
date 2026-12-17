# 11_agent_planner.py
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


def search_documents(query: str, top_k: int = 3) -> list[dict]:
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


def search_by_category(query: str, category: str, top_k: int = 3) -> list[dict]:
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
        WHERE category = %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, (query_embedding, category, query_embedding, top_k))
    rows = cur.fetchall()
    return [
        {"title": r[0], "body": r[1], "category": r[2], "similarity": round(r[3], 4)}
        for r in rows
    ]


def list_categories() -> list[dict]:
    cur.execute("SELECT category, COUNT(*) as count FROM documents GROUP BY category ORDER BY count DESC;")
    rows = cur.fetchall()
    return [{"category": r[0], "count": r[1]} for r in rows]


tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_documents",
            description="Search all categories for relevant documents.",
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
            description="Search only the documents in a specific category.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Search query"),
                    "category": types.Schema(type=types.Type.STRING, description="Category name (ML/Python/Cloud)"),
                    "top_k": types.Schema(type=types.Type.INTEGER, description="Number of results"),
                },
                required=["query", "category"],
            ),
        ),
        types.FunctionDeclaration(
            name="list_categories",
            description="Get the list of categories in the DB.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
    ]
)


def dispatch(func_name: str, func_args: dict):
    if func_name == "search_documents":
        return search_documents(**func_args)
    elif func_name == "search_by_category":
        return search_by_category(**func_args)
    elif func_name == "list_categories":
        return list_categories()
    return {"error": f"unknown function: {func_name}"}


def generate_with_retry(contents, tools_obj, system_instruction=None, max_attempts=5):
    for attempt in range(max_attempts):
        try:
            config_args = {"tools": [tools_obj]}
            if system_instruction:
                config_args["system_instruction"] = system_instruction
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
                config=types.GenerateContentConfig(**config_args),
            )
        except Exception as e:
            if ("503" in str(e) or "429" in str(e)) and attempt < max_attempts - 1:
                wait = (attempt + 1) * 10
                print(f"Server busy, retrying in {wait}s ({attempt+1}/{max_attempts-1})...")
                time.sleep(wait)
            else:
                raise


# ══════════════════════════════════════════
# Phase 1: Plan
# First let the LLM think about "what to do and in which order"
# ══════════════════════════════════════════
def plan(task: str) -> str:
    print(f"\n[Phase 1] Making a plan...")

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"""Make an execution plan to accomplish the task below.
Available tools: search_documents, search_by_category, list_categories

Task: {task}

Write the plan briefly as a bulleted list (3–5 steps).""",
    )
    plan_text = response.candidates[0].content.parts[0].text
    print(f"Plan:\n{plan_text}")
    return plan_text


# ══════════════════════════════════════════
# Phase 2: Execute
# Run the agent according to the plan
# ══════════════════════════════════════════
def execute(task: str, plan_text: str, max_steps: int = 8) -> str:
    print(f"\n[Phase 2] Executing the plan...")

    system_instruction = f"""Carry out the task according to the plan below.

Plan:
{plan_text}

Follow the plan, gather information with the tools at each step, then generate the final answer."""

    contents = [types.Content(role="user", parts=[types.Part(text=task)])]

    for step in range(max_steps):
        print(f"\n[Step {step + 1}]")

        response = generate_with_retry(contents, tools, system_instruction)

        candidates = response.candidates
        if not candidates or not candidates[0].content or not candidates[0].content.parts:
            return "(Could not get an answer)"

        part = candidates[0].content.parts[0]

        if part.function_call:
            func_name = part.function_call.name
            func_args = dict(part.function_call.args)
            print(f"  → {func_name}({func_args})")

            result = dispatch(func_name, func_args)
            print(f"  → {len(result) if isinstance(result, list) else result} results")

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
            text_parts = [p.text for p in candidates[0].content.parts if hasattr(p, 'text') and p.text]
            return "\n".join(text_parts) if text_parts else "(Could not get an answer)"

    return "Reached the maximum number of steps."


# ══════════════════════════════════════════
# Phase 3: Evaluate
# Evaluate whether the result satisfies the task
# ══════════════════════════════════════════
def evaluate(task: str, result: str) -> str:
    print(f"\n[Phase 3] Evaluating the result...")

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"""Evaluate the task and answer below.

Task: {task}

Answer: {result}

Evaluation criteria:
1. Does it meet the task's requirements? (Yes/No)
2. Point out any missing information
3. Overall rating (1–5)

Answer briefly.""",
    )
    evaluation = response.candidates[0].content.parts[0].text
    print(f"Evaluation result:\n{evaluation}")
    return evaluation


# ══════════════════════════════════════════
# Run Plan→Execute→Evaluate end to end
# ══════════════════════════════════════════
def plan_execute_evaluate(task: str):
    print(f"\n{'='*60}")
    print(f"Task: {task}")
    print(f"{'='*60}")

    # Phase 1: Plan
    plan_text = plan(task)

    # Phase 2: Execute
    result = execute(task, plan_text)
    print(f"\n[Execution result]\n{result}")

    # Phase 3: Evaluate
    evaluate(task, result)


# ══════════════════════════════════════════
# Run
# ══════════════════════════════════════════
plan_execute_evaluate(
    "Research both machine learning and cloud technology,"
    " and summarize the main topics of each."
)