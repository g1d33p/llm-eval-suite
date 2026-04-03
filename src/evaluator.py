"""
evaluator.py
Scores LLM responses against golden set answers using:
- Faithfulness (does it contradict the context?)
- Answer relevance (does it answer the question?)
- Completeness (does it cover key points?)
- Groundedness score (overlap with expected answer)
"""

import json
import re
import os
from difflib import SequenceMatcher
from dotenv import load_dotenv

load_dotenv()

def load_golden_set(path: str = None) -> list:
    """Load golden test questions."""
    path = path or os.getenv("GOLDEN_SET_PATH", "data/golden_set.json")
    with open(path, "r") as f:
        return json.load(f)

def token_overlap_score(text1: str, text2: str) -> float:
    """Calculate token overlap between two texts (0-1)."""
    tokens1 = set(text1.lower().split())
    tokens2 = set(text2.lower().split())
    if not tokens1 or not tokens2:
        return 0.0
    overlap = tokens1.intersection(tokens2)
    return round(len(overlap) / max(len(tokens1), len(tokens2)), 3)

def sequence_similarity(text1: str, text2: str) -> float:
    """Calculate sequence similarity between two texts (0-1)."""
    return round(SequenceMatcher(None, text1.lower(), text2.lower()).ratio(), 3)

def relevance_score(question: str, response: str) -> float:
    """
    Score how relevant the response is to the question.
    Checks if key question terms appear in the response.
    """
    # Extract key terms from question (remove stop words)
    stop_words = {"what", "is", "the", "a", "an", "how", "why", "when",
                  "where", "who", "which", "does", "do", "would", "could",
                  "should", "and", "or", "in", "of", "to", "for", "with"}
    question_terms = [
        w.lower().strip("?.,") 
        for w in question.split() 
        if w.lower() not in stop_words and len(w) > 2
    ]
    if not question_terms:
        return 0.5
    response_lower = response.lower()
    matched = sum(1 for term in question_terms if term in response_lower)
    return round(matched / len(question_terms), 3)

def completeness_score(expected: str, response: str) -> float:
    """
    Score how complete the response is compared to expected answer.
    Uses token overlap as a proxy for completeness.
    """
    return token_overlap_score(expected, response)

def faithfulness_score(context: str, response: str) -> float:
    """
    Score how faithful the response is to the provided context.
    A simple proxy: does the response use vocabulary from the context?
    """
    return token_overlap_score(context, response)

def evaluate_response(question: str, expected: str, context: str, response: str) -> dict:
    """Run all eval metrics on a single response using semantic similarity."""
    if not response or len(response.strip()) < 10:
        return {
            "relevance": 0.0,
            "completeness": 0.0,
            "faithfulness": 0.0,
            "groundedness": 0.0,
            "overall": 0.0
        }
    
    try:
        from sentence_transformers import SentenceTransformer, util
        model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Semantic similarity scores (0-1)
        resp_emb = model.encode(response, convert_to_tensor=True)
        exp_emb = model.encode(expected, convert_to_tensor=True)
        ctx_emb = model.encode(context, convert_to_tensor=True)
        q_emb = model.encode(question, convert_to_tensor=True)
        
        groundedness = float(util.cos_sim(resp_emb, exp_emb)[0][0])
        faithfulness = float(util.cos_sim(resp_emb, ctx_emb)[0][0])
        relevance = float(util.cos_sim(resp_emb, q_emb)[0][0])
        completeness = (groundedness + faithfulness) / 2
        
    except Exception:
        # Fallback to lexical if sentence-transformers fails
        relevance = relevance_score(question, response)
        completeness = completeness_score(expected, response)
        faithfulness = faithfulness_score(context, response)
        groundedness = sequence_similarity(expected, response)
    
    overall = round(
        (relevance * 0.3) +
        (completeness * 0.3) +
        (faithfulness * 0.2) +
        (groundedness * 0.2),
        3
    )
    
    return {
        "relevance": round(relevance, 3),
        "completeness": round(completeness, 3),
        "faithfulness": round(faithfulness, 3),
        "groundedness": round(groundedness, 3),
        "overall": overall
    }

def run_evaluation(benchmark_results: list, golden_set: list) -> list:
    """
    Run full evaluation across all benchmark results and golden set.
    Returns enriched results with eval scores.
    """
    eval_results = []
    
    for item in golden_set:
        item_result = {
            "id": item["id"],
            "question": item["question"],
            "category": item["category"],
            "expected_answer": item["expected_answer"],
            "model_results": []
        }
        
        for model_result in benchmark_results:
            if not model_result.get("success"):
                continue
                
            scores = evaluate_response(
                question=item["question"],
                expected=item["expected_answer"],
                context=item["context"],
                response=model_result.get("response", "")
            )
            
            item_result["model_results"].append({
                "model": model_result["model"],
                "response": model_result.get("response", "")[:300] + "...",
                "latency_ms": model_result["latency_ms"],
                "tokens": model_result["tokens"],
                "cost_usd": model_result["cost_usd"],
                "scores": scores
            })
        
        eval_results.append(item_result)
        print(f"  ✅ Evaluated Q{item['id']}: {item['question'][:50]}...")
    
    return eval_results

def aggregate_scores(eval_results: list) -> dict:
    """Aggregate scores per model across all questions."""
    model_totals = {}
    
    for item in eval_results:
        for mr in item["model_results"]:
            model = mr["model"]
            if model not in model_totals:
                model_totals[model] = {
                    "relevance": [],
                    "completeness": [],
                    "faithfulness": [],
                    "groundedness": [],
                    "overall": [],
                    "latency_ms": [],
                    "tokens": [],
                    "cost_usd": []
                }
            scores = mr["scores"]
            model_totals[model]["relevance"].append(scores["relevance"])
            model_totals[model]["completeness"].append(scores["completeness"])
            model_totals[model]["faithfulness"].append(scores["faithfulness"])
            model_totals[model]["groundedness"].append(scores["groundedness"])
            model_totals[model]["overall"].append(scores["overall"])
            model_totals[model]["latency_ms"].append(mr["latency_ms"])
            model_totals[model]["tokens"].append(mr["tokens"])
            model_totals[model]["cost_usd"].append(mr["cost_usd"])
    
    aggregated = {}
    for model, data in model_totals.items():
        aggregated[model] = {
            metric: round(sum(vals) / len(vals), 3) if vals else 0.0
            for metric, vals in data.items()
        }
        aggregated[model]["total_cost_usd"] = round(sum(data["cost_usd"]), 6)
    
    return aggregated

if __name__ == "__main__":
    # Quick test
    sample_response = "RAG is a technique that retrieves relevant documents and uses them to ground LLM responses, reducing hallucination."
    scores = evaluate_response(
        question="What is retrieval-augmented generation (RAG)?",
        expected="RAG is a technique that combines information retrieval with text generation.",
        context="RAG stands for Retrieval-Augmented Generation.",
        response=sample_response
    )
    print("Sample scores:", json.dumps(scores, indent=2))
