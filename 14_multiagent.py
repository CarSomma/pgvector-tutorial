# 14_multiagent.py
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from multiagent.orchestrator import run_orchestrator

def main():
    questions = [
        "Explain the evaluation metrics in the ML category in detail",
        "How can I reduce AWS costs?",
    ]

    for question in questions:
        result = run_orchestrator(question)

        time.sleep(30)  # ← wait 30s between questions
        print(f"\nFinal answer:")
        print(result["answer"])
        print(f"\nQuality scores:")
        q = result["quality"]
        print(f"  Faithfulness:  {q.get('faithfulness', 'N/A')}")
        print(f"  Relevancy:     {q.get('relevancy', 'N/A')}")
        print(f"  Completeness:  {q.get('completeness', 'N/A')}")
        print(f"  Overall:       {q.get('overall', 'N/A')}")
        print(f"  Improved:       {'Yes' if result['improved'] else 'No'}")
        print(f"  Documents used: {result['docs_count']}")
        print("\n" + "="*60)


if __name__ == "__main__":
    main()