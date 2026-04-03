"""
ab_tester.py
A/B tests two prompt variants against the same inputs
and determines statistical significance of quality differences.
"""

import json
import numpy as np
from scipy import stats
from dotenv import load_dotenv

load_dotenv()

# Define A/B prompt variants to test
# Same task, different prompt styles
PROMPT_VARIANTS = {
    "summarization": {
        "task": "Summarize a customer complaint about a delayed software product delivery",
        "input": "I ordered the software license three weeks ago and still haven't received the activation key. I've emailed support twice and got automated responses. This is completely unacceptable for a $500 purchase. I need this resolved immediately or I want a full refund.",
        "variant_a": {
            "label": "direct",
            "description": "Direct instruction prompt",
            "prompt": "Summarize the following customer complaint in 2-3 sentences:\n\n{input}"
        },
        "variant_b": {
            "label": "structured",
            "description": "Structured role + format prompt",
            "prompt": "You are a customer service analyst. Read the complaint below and provide:\n1. Core issue (1 sentence)\n2. Customer emotion (1 word)\n3. Recommended action (1 sentence)\n\nComplaint: {input}"
        }
    },
    "explanation": {
        "task": "Explain what machine learning is to a non-technical business stakeholder",
        "input": "machine learning for business",
        "variant_a": {
            "label": "simple",
            "description": "Simple direct prompt",
            "prompt": "Explain machine learning in simple terms for a business person: {input}"
        },
        "variant_b": {
            "label": "analogy_driven",
            "description": "Analogy-driven prompt",
            "prompt": "Explain machine learning to a non-technical business executive using a real-world business analogy. Keep it under 100 words. Topic: {input}"
        }
    }
}

def score_response_quality(response: str, question: str = "") -> dict:
    """
    Score response quality on multiple dimensions.
    Returns scores between 0 and 1.
    """
    if not response or len(response.strip()) < 5:
        return {"length_score": 0, "structure_score": 0, "clarity_score": 0, "overall": 0}
    
    words = response.split()
    word_count = len(words)
    
    # Length score — penalize too short (<20 words) or too long (>300 words)
    if word_count < 20:
        length_score = word_count / 20
    elif word_count > 300:
        length_score = max(0.5, 1 - (word_count - 300) / 300)
    else:
        length_score = 1.0
    
    # Structure score — does it have organized structure?
    structure_markers = ["\n", "1.", "2.", "3.", "-", "•", ":", "First", "Second", "Finally"]
    structure_score = min(1.0, sum(1 for m in structure_markers if m in response) / 3)
    
    # Clarity score — average word length proxy for clarity (shorter = clearer)
    avg_word_len = sum(len(w) for w in words) / max(len(words), 1)
    clarity_score = max(0, 1 - (avg_word_len - 4) / 10)
    
    overall = round((length_score * 0.3 + structure_score * 0.4 + clarity_score * 0.3), 3)
    
    return {
        "length_score": round(length_score, 3),
        "structure_score": round(structure_score, 3),
        "clarity_score": round(clarity_score, 3),
        "overall": overall,
        "word_count": word_count
    }

def run_ab_test(benchmark_fn, test_name: str, variant_config: dict, n_runs: int = 3) -> dict:
    """
    Run A/B test with multiple runs per variant and calculate significance.
    """
    print(f"\n🧪 A/B Test: {test_name}")
    print(f"  Variant A: {variant_config['variant_a']['description']}")
    print(f"  Variant B: {variant_config['variant_b']['description']}")
    
    scores_a = []
    scores_b = []
    raw_results = {"variant_a": [], "variant_b": []}
    
    input_text = variant_config["input"]
    
    for run in range(n_runs):
        print(f"\n  Run {run + 1}/{n_runs}...")
        
        # Test variant A
        prompt_a = variant_config["variant_a"]["prompt"].format(input=input_text)
        results_a = benchmark_fn(prompt_a)
        for r in results_a:
            if r.get("success") and r.get("response"):
                score = score_response_quality(r["response"])
                scores_a.append(score["overall"])
                raw_results["variant_a"].append({
                    "run": run + 1,
                    "model": r["model"],
                    "response_preview": r["response"][:200],
                    "scores": score
                })
        
        # Test variant B
        prompt_b = variant_config["variant_b"]["prompt"].format(input=input_text)
        results_b = benchmark_fn(prompt_b)
        for r in results_b:
            if r.get("success") and r.get("response"):
                score = score_response_quality(r["response"])
                scores_b.append(score["overall"])
                raw_results["variant_b"].append({
                    "run": run + 1,
                    "model": r["model"],
                    "response_preview": r["response"][:200],
                    "scores": score
                })
    
    # Statistical significance test
    stat_result = calculate_significance(scores_a, scores_b)
    
    winner = "variant_b" if np.mean(scores_b) > np.mean(scores_a) else "variant_a"
    winner_label = variant_config[winner]["label"]
    
    improvement = 0.0
    if scores_a and scores_b:
        base = np.mean(scores_a)
        improvement = round(((np.mean(scores_b) - base) / max(base, 0.001)) * 100, 1)
    
    result = {
        "test_name": test_name,
        "task": variant_config["task"],
        "variant_a": {
            "label": variant_config["variant_a"]["label"],
            "description": variant_config["variant_a"]["description"],
            "mean_score": round(float(np.mean(scores_a)), 3) if scores_a else 0,
            "scores": scores_a
        },
        "variant_b": {
            "label": variant_config["variant_b"]["label"],
            "description": variant_config["variant_b"]["description"],
            "mean_score": round(float(np.mean(scores_b)), 3) if scores_b else 0,
            "scores": scores_b
        },
        "statistical_significance": stat_result,
        "winner": winner,
        "winner_label": winner_label,
        "improvement_pct": improvement,
        "raw_results": raw_results
    }
    
    print(f"\n  📊 Results:")
    print(f"     Variant A ({variant_config['variant_a']['label']}): {result['variant_a']['mean_score']}")
    print(f"     Variant B ({variant_config['variant_b']['label']}): {result['variant_b']['mean_score']}")
    print(f"     Winner: {winner_label} ({improvement:+.1f}%)")
    print(f"     Significant: {stat_result['is_significant']} (p={stat_result['p_value']})")
    
    return result

def calculate_significance(scores_a: list, scores_b: list) -> dict:
    """Run t-test to determine statistical significance."""
    if len(scores_a) < 2 or len(scores_b) < 2:
        return {
            "test": "t-test",
            "p_value": None,
            "is_significant": False,
            "note": "Not enough samples for significance testing"
        }
    
    t_stat, p_value = stats.ttest_ind(scores_a, scores_b)
    
    return {
        "test": "independent t-test",
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_value), 4),
        "is_significant": p_value < 0.05,
        "confidence": f"{round((1 - p_value) * 100, 1)}%"
    }

def run_all_ab_tests(benchmark_fn, n_runs: int = 3) -> list:
    """Run all defined A/B tests."""
    print("\n🧪 Starting A/B prompt testing framework...")
    results = []
    for test_name, config in PROMPT_VARIANTS.items():
        result = run_ab_test(benchmark_fn, test_name, config, n_runs=n_runs)
        results.append(result)
    return results

if __name__ == "__main__":
    # Quick scoring test
    sample = "The customer is unhappy about a delayed delivery. Core issue: activation key not received. Recommended action: send key immediately or refund."
    scores = score_response_quality(sample)
    print("Sample quality scores:", json.dumps(scores, indent=2))
