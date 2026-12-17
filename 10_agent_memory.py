# 10_agent_memory.py
import psycopg2
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import time
import json
from datetime import datetime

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
# Long-term Memory: persisted to a file
# ══════════════════════════════════════════
MEMORY_FILE = "agent_memory.json"

def load_memory() -> dict:
    """Load the saved memory"""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"facts": [], "searches": []}

def save_memory(memory: dict):
    """Save the memory to a file"""
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════
# Tool definitions (search + memory operations)
# ══════════════════════════════════════════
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


def remember_fact(fact: str) -> dict:
    """Save important information to long-term memory"""
    memory = load_memory()
    memory["facts"].append({
        "fact": fact,
        "timestamp": datetime.now().isoformat()
    })
    save_memory(memory)
    return {"status": "Saved", "fact": fact}


def recall_facts() -> list[dict]:
    """Retrieve saved information from long-term memory"""
    memory = load_memory()
    return memory["facts"]


def clear_memory() -> dict:
    """Reset long-term memory"""
    save_memory({"facts": [], "searches": []})
    return {"status": "Memory cleared"}


tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_documents",
            description="Search documents in the vector DB.",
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
            name="remember_fact",
            description="Save important information or things learned to long-term memory."
                        " Save here any information you want to use in future conversations.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "fact": types.Schema(type=types.Type.STRING, description="Information to save"),
                },
                required=["fact"],
            ),
        ),
        types.FunctionDeclaration(
            name="recall_facts",
            description="Retrieve the information stored in long-term memory."
                        " Use when you want to check what you learned before.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={},
            ),
        ),
        types.FunctionDeclaration(
            name="clear_memory",
            description="Delete everything in long-term memory and reset it.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={},
            ),
        ),
    ]
)


def dispatch(func_name: str, func_args: dict):
    if func_name == "search_documents":
        return search_documents(**func_args)
    elif func_name == "remember_fact":
        return remember_fact(**func_args)
    elif func_name == "recall_facts":
        return recall_facts()
    elif func_name == "clear_memory":
        return clear_memory()
    return {"error": f"unknown function: {func_name}"}


def generate_with_retry(contents, tools_obj, system_instruction=None, max_attempts=5):
    for attempt in range(max_attempts):
        try:
            config = types.GenerateContentConfig(tools=[tools_obj])
            if system_instruction:
                config = types.GenerateContentConfig(
                    tools=[tools_obj],
                    system_instruction=system_instruction,
                )
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
                config=config,
            )
        except Exception as e:
            if ("503" in str(e) or "429" in str(e)) and attempt < max_attempts - 1:
                wait = (attempt + 1) * 10
                print(f"Server busy, retrying in {wait}s ({attempt+1}/{max_attempts-1})...")
                time.sleep(wait)
            else:
                raise


def agent(task: str, max_steps: int = 8) -> str:
    print(f"\nTask: {task}")
    print("=" * 60)

    # System prompt: the agent's role and guidelines
    system_instruction = """You are a learning-support agent.
- When you learn important information, save it to long-term memory with remember_fact
- At the start of a task, check past memories with recall_facts
- Use your memory to give higher-quality answers"""

    contents = [types.Content(role="user", parts=[types.Part(text=task)])]

    for step in range(8):
        print(f"\n[Step {step + 1}] Reasoning...")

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

            if isinstance(result, list):
                print(f"  → {len(result)} results")
            else:
                print(f"  → {result}")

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
            print(f"\n[Done] Completed in {step + 1} steps")
            return "\n".join(text_parts) if text_parts else "(Could not get an answer)"

    return "Reached the maximum number of steps."


# ══════════════════════════════════════════
# Run
# ══════════════════════════════════════════

# 1st run: learn and save to memory
print(agent(
    "Look up the F1 score and save the key points to long-term memory."
))

# 2nd run: answer using memory (should be answerable without searching the DB again)
print(agent(
    "Recall what you learned earlier about the F1 score and summarize it briefly."
))