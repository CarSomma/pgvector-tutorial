# llmops/prompt_registry.py
"""
Prompt version management

Changing a prompt can greatly change RAG answer quality.
Tracks and manages which prompt version is in use.
"""
import json
import hashlib
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class PromptVersion:
    version: str           # "v1.0.0"
    name: str              # "rag_answer_prompt"
    template: str          # Prompt template
    description: str       # Description of the change
    created_at: str        # Created at
    hash: str              # Template hash


REGISTRY_FILE = "llmops/prompt_versions.json"

# ── Prompt template definitions ───────────────────────────────
PROMPTS = {
    "rag_answer": {
        "v1.0.0": {
            "template": """Answer the question using the documents below.

# Reference documents
{context}

# Question
{question}

# Answer""",
            "description": "Initial version",
        },
        "v1.1.0": {
            "template": """Answer the question using the documents below.
If the documents do not cover it, answer "This is not covered in the documents."

# Reference documents
{context}

# Question
{question}

# Answer (concise, based on the documents)""",
            "description": "Hallucination countermeasure: explicitly forbid answering with information outside the documents",
        },
        "v1.2.0": {
            "template": """You are a document search assistant.
Answer the question based only on the content of the documents below.

Constraints:
- Do not answer with information that is not in the documents
- Do not guess or fill in gaps
- If unknown, answer "This is not covered in the documents."

# Reference documents
{context}

# Question
{question}

# Answer""",
            "description": "Security hardening: system-prompt format with explicit role and constraints",
        },
    }
}


def get_prompt(name: str, version: str = "latest") -> str:
    """Get a prompt template"""
    if name not in PROMPTS:
        raise ValueError(f"Prompt '{name}' not found")

    versions = PROMPTS[name]

    if version == "latest":
        version = sorted(versions.keys())[-1]

    if version not in versions:
        raise ValueError(f"Version '{version}' not found")

    return versions[version]["template"]


def list_versions(name: str) -> list[dict]:
    """Return the list of prompt versions"""
    if name not in PROMPTS:
        raise ValueError(f"Prompt '{name}' not found")

    result = []
    for version, info in PROMPTS[name].items():
        template_hash = hashlib.md5(info["template"].encode()).hexdigest()[:8]
        result.append({
            "version": version,
            "description": info["description"],
            "hash": template_hash,
        })
    return result


def compare_versions(name: str, v1: str, v2: str) -> dict:
    """Compare the differences between two versions"""
    t1 = get_prompt(name, v1)
    t2 = get_prompt(name, v2)

    lines1 = set(t1.split("\n"))
    lines2 = set(t2.split("\n"))

    added = lines2 - lines1
    removed = lines1 - lines2

    return {
        "added_lines": len(added),
        "removed_lines": len(removed),
        "char_diff": len(t2) - len(t1),
        "sample_added": list(added)[:3],
    }


# ── Run ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Prompt versions ===\n")
    for version_info in list_versions("rag_answer"):
        print(f"  {version_info['version']} [{version_info['hash']}] - {version_info['description']}")

    print("\n=== Diff v1.0.0 → v1.2.0 ===")
    diff = compare_versions("rag_answer", "v1.0.0", "v1.2.0")
    print(f"  Lines added: {diff['added_lines']}")
    print(f"  Lines removed: {diff['removed_lines']}")
    print(f"  Character change: {diff['char_diff']:+d}")

    print("\n=== Prompt of the latest version (v1.2.0) ===")
    print(get_prompt("rag_answer", "latest"))