# multiagent/quality_worker.py
"""
Quality-check worker

Role: evaluates the quality of generated answers
Responsibilities: quality evaluation only (no search or answer generation)
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google import genai
from google.genai import types
from dotenv import load_dotenv
import time

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Quality-check worker system prompt
QUALITY_WORKER_SYSTEM = """You are an expert in evaluating answer quality.
Evaluate the given set of "question, reference documents, answer".

Evaluation criteria:
1. Faithfulness: is the answer based on the documents? (0.0–1.0)
2. Relevancy: does it answer the question correctly? (0.0–1.0)
3. Completeness: does it include the necessary information? (0.0–1.0)

Always return the following JSON format:
{
  "faithfulness": 0.0–1.0,
  "relevancy": 0.0–1.0,
  "completeness": 0.0–1.0,
  "overall": 0.0–1.0,
  "feedback": "describe any improvements"
}
"""


def run_quality_worker(question: str, docs: list[dict], answer: str) -> dict:
    """
    Main function of the quality-check worker

    Args:
        question: the original question
        docs: the retrieved documents
        answer: the answer to evaluate

    Returns:
        {
            "faithfulness": float,
            "relevancy": float,
            "completeness": float,
            "overall": float,
            "feedback": str,
            "worker": "quality"
        }
    """
    print(f"  [Quality worker] Evaluating answer quality...")

    context = "\n\n".join([f"【{d['title']}】\n{d['body']}" for d in docs])

    prompt = f"""Evaluate the following.

# Question
{question}

# Reference documents
{context}

# Answer to evaluate
{answer}

Return the evaluation result in JSON format."""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=QUALITY_WORKER_SYSTEM,
                ),
            )
            break
        except Exception as e:
            if ("503" in str(e) or "429" in str(e)) and attempt < 2:
                time.sleep((attempt + 1) * 10)
            else:
                raise

    import json
    import re
    raw = response.text.strip()
    # Extract the JSON block
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            result["worker"] = "quality"
            print(f"  [Quality worker] Overall: {result.get('overall', 'N/A')}")
            return result
        except json.JSONDecodeError:
            pass

    # Default when parsing fails
    print(f"  [Quality worker] Failed to parse the evaluation, using default values")
    return {
        "faithfulness": 0.5,
        "relevancy": 0.5,
        "completeness": 0.5,
        "overall": 0.5,
        "feedback": "Could not get an evaluation",
        "worker": "quality",
    }