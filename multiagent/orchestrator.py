# multiagent/orchestrator.py
"""
Orchestrator

Role: receives the user's question, instructs the workers and merges their results
Responsibilities: task decomposition, calling workers, merging results
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google import genai
from google.genai import types
from dotenv import load_dotenv
from multiagent.search_worker import run_search_worker
from multiagent.quality_worker import run_quality_worker
import time

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Orchestrator system prompt
ORCHESTRATOR_SYSTEM = """You are an orchestrator that breaks tasks down and instructs multiple workers.

Your role:
1. Receive the user's question
2. Generate an answer from the documents retrieved by the search worker
3. Check the quality-check result and improve the answer if needed
4. Return the final answer to the user

Constraints:
- Base the answer on the reference documents
- Improve the answer if the quality score is below 0.7
- Aim for concise, accurate answers
"""


def generate_answer(question: str, docs: list[dict]) -> str:
    """Generate an answer from the search results"""
    time.sleep(15)  # ← add this line (rate-limit workaround)
    context = "\n\n".join([f"【{d['title']}】\n{d['body']}" for d in docs])

    prompt = f"""Answer the question using the documents below.

# Reference documents
{context}

# Question
{question}

# Answer (concise, based on the documents)"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=ORCHESTRATOR_SYSTEM,
                ),
            )
            return response.text
        except Exception as e:
            if ("503" in str(e) or "429" in str(e)) and attempt < 2:
                time.sleep((attempt + 1) * 10)
            else:
                raise
    return "Could not generate an answer."


def improve_answer(question: str, docs: list[dict], answer: str, feedback: str) -> str:
    """Improve the answer based on the quality-check feedback"""
    context = "\n\n".join([f"【{d['title']}】\n{d['body']}" for d in docs])

    prompt = f"""Improve the answer below.

# Question
{question}

# Reference documents
{context}

# Current answer
{answer}

# Improvement feedback
{feedback}

# Improved answer"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return response.text
        except Exception as e:
            if ("503" in str(e) or "429" in str(e)) and attempt < 2:
                time.sleep((attempt + 1) * 10)
            else:
                raise
    return answer


def run_orchestrator(question: str) -> dict:
    """
    Main function of the orchestrator

    Flow:
    1. Ask the search worker to search
    2. Generate an answer from the search results
    3. Ask the quality-check worker to evaluate it
    4. Improve the answer if the score is low
    5. Return the final answer

    Args:
        question: the user's question

    Returns:
        {
            "answer": final answer,
            "quality": quality score,
            "docs_count": number of documents retrieved,
            "improved": whether the answer was improved
        }
    """
    print(f"\n{'='*60}")
    print(f"Orchestrator started")
    print(f"Question: {question}")
    print(f"{'='*60}")

    # ── Step 1: ask the search worker to search ─────────────
    print("\n[Step 1] Asking the search worker...")
    search_result = run_search_worker(question)
    docs = search_result["docs"]

    if not docs:
        return {
            "answer": "No relevant documents were found.",
            "quality": {"overall": 0.0},
            "docs_count": 0,
            "improved": False,
        }

    print(f"  → Retrieved {len(docs)} documents")

    # ── Step 2: generate the answer ──────────────────────────
    print("\n[Step 2] Generating the answer...")
    answer = generate_answer(question, docs)
    print(f"  → Answer generated ({len(answer)} characters)")

    # ── Step 3: ask the quality-check worker to evaluate ────
    print("\n[Step 3] Asking the quality-check worker...")
    quality = run_quality_worker(question, docs, answer)

    improved = False

    # ── Step 4: improve if quality is low ───────────────────
    if quality.get("overall", 0) < 0.7:
        print(f"\n[Step 4] Quality score {quality.get('overall')} < 0.7 → improving the answer...")
        feedback = quality.get("feedback", "Please improve the answer")
        answer = improve_answer(question, docs, answer, feedback)
        improved = True
        print(f"  → Answer improved")
    else:
        print(f"\n[Step 4] Quality score {quality.get('overall')} ≥ 0.7 → no improvement needed")

    print(f"\n{'='*60}")
    print("Orchestrator finished")
    print(f"{'='*60}")

    return {
        "answer": answer,
        "quality": quality,
        "docs_count": len(docs),
        "improved": improved,
    }