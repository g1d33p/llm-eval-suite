"""
benchmarker.py
Sends prompts to two local Ollama models:
- llama3.1 (primary)
- mistral (secondary)
Records latency, token count, and cost estimates.
"""

import time
import json
import httpx
import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PRIMARY_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
SECONDARY_MODEL = "mistral"

def query_ollama_model(prompt: str, model: str) -> dict:
    """Query a specific local Ollama model."""
    start = time.time()
    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=180.0
        )
        data = response.json()
        latency = round((time.time() - start) * 1000, 2)
        text = data.get("response", "")
        tokens = data.get("eval_count", len(text.split()))
        return {
            "model": f"ollama/{model}",
            "response": text,
            "latency_ms": latency,
            "tokens": tokens,
            "cost_usd": 0.0,
            "success": True
        }
    except Exception as e:
        return {
            "model": f"ollama/{model}",
            "response": "",
            "latency_ms": 0,
            "tokens": 0,
            "cost_usd": 0.0,
            "success": False,
            "error": str(e)
        }

def benchmark_all(prompt: str) -> list:
    """Run the same prompt through all models."""
    print(f"\n🔄 Benchmarking: {prompt[:60]}...")
    results = []

    print(f"  → Querying {PRIMARY_MODEL}...")
    r1 = query_ollama_model(prompt, PRIMARY_MODEL)
    results.append(r1)
    status1 = "✅" if r1["success"] else "❌"
    print(f"  {status1} {r1['model']} | {r1['latency_ms']}ms | {r1['tokens']} tokens | $0.0")

    print(f"  → Querying {SECONDARY_MODEL}...")
    r2 = query_ollama_model(prompt, SECONDARY_MODEL)
    results.append(r2)
    status2 = "✅" if r2["success"] else "❌"
    print(f"  {status2} {r2['model']} | {r2['latency_ms']}ms | {r2['tokens']} tokens | $0.0")

    return results

if __name__ == "__main__":
    test_prompt = "What is RAG? Explain in 3 sentences."
    results = benchmark_all(test_prompt)
    print(json.dumps(results, indent=2))
