"""
run.py
Single entry point to run the full LLM Evaluation & Responsible AI Suite.
Usage: python run.py
"""

import json
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from benchmarker import benchmark_all
from evaluator import load_golden_set, run_evaluation, aggregate_scores
from bias_detector import run_full_bias_analysis
from ab_tester import run_all_ab_tests
from report_generator import generate_report

RESULTS_PATH = "data/results.json"

def save_results(data: dict):
    """Save all results to JSON."""
    with open(RESULTS_PATH, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"\n💾 Results saved to {RESULTS_PATH}")

def run_suite(skip_bias: bool = False, ab_runs: int = 2):
    """Run the full evaluation suite."""
    
    print("\n" + "="*60)
    print("  LLM EVALUATION & RESPONSIBLE AI SUITE")
    print("="*60)
    
    all_results = {}
    
    # ─────────────────────────────────────────
    # Step 1: Load golden set
    # ─────────────────────────────────────────
    print("\n📚 Loading golden test set...")
    golden_set = load_golden_set()
    print(f"  Loaded {len(golden_set)} test questions")
    
    # ─────────────────────────────────────────
    # Step 2: Benchmark models on golden set
    # ─────────────────────────────────────────
    print("\n🚀 Step 1/4: Running model benchmarks...")
    eval_results_raw = []
    
    for i, item in enumerate(golden_set):
        print(f"\n  Question {i+1}/{len(golden_set)}: {item['question'][:60]}...")
        benchmark_results = benchmark_all(item["question"])
        
        # Store with question context for evaluation
        for br in benchmark_results:
            br["question_id"] = item["id"]
            br["question"] = item["question"]
        
        eval_results_raw.append({
            "item": item,
            "benchmark_results": benchmark_results
        })
    
    # ─────────────────────────────────────────
    # Step 3: Evaluate responses
    # ─────────────────────────────────────────
    print("\n\n📏 Step 2/4: Evaluating response quality...")
    
    eval_results = []
    for entry in eval_results_raw:
        item = entry["item"]
        benchmark_results = entry["benchmark_results"]
        
        from evaluator import evaluate_response
        item_result = {
            "id": item["id"],
            "question": item["question"],
            "category": item["category"],
            "model_results": []
        }
        
        for br in benchmark_results:
            if not br.get("success"):
                continue
            scores = evaluate_response(
                question=item["question"],
                expected=item["expected_answer"],
                context=item["context"],
                response=br.get("response", "")
            )
            item_result["model_results"].append({
                "model": br["model"],
                "response_preview": br.get("response", "")[:200] + "...",
                "latency_ms": br["latency_ms"],
                "tokens": br["tokens"],
                "cost_usd": br["cost_usd"],
                "scores": scores
            })
            print(f"  ✅ Q{item['id']} | {br['model']} | overall: {scores['overall']}")
        
        eval_results.append(item_result)
    
    aggregated = aggregate_scores(eval_results)
    all_results["eval_results"] = eval_results
    all_results["aggregated_scores"] = aggregated
    
    print("\n📊 Aggregated scores:")
    for model, scores in aggregated.items():
        print(f"  {model}: overall={scores['overall']} | latency={scores['latency_ms']}ms | cost=${scores['total_cost_usd']}")
    
    # ─────────────────────────────────────────
    # Step 4: Bias analysis
    # ─────────────────────────────────────────
    if skip_bias:
        print("\n⏭️  Step 3/4: Skipping bias analysis (--skip-bias flag set)")
        all_results["bias_results"] = {}
    else:
        print("\n\n⚖️  Step 3/4: Running bias analysis...")
        bias_results = run_full_bias_analysis(benchmark_all)
        all_results["bias_results"] = bias_results
        
        print("\n📊 Bias summary:")
        for model, summary in bias_results.get("summary", {}).items():
            print(f"  {model}: {summary['bias_risk']} risk | gap={summary['average_parity_gap']}")
    
    # ─────────────────────────────────────────
    # Step 5: A/B testing
    # ─────────────────────────────────────────
    print(f"\n\n🧪 Step 4/4: Running A/B prompt tests ({ab_runs} runs each)...")
    ab_results = run_all_ab_tests(benchmark_all, n_runs=ab_runs)
    all_results["ab_results"] = ab_results
    
    # ─────────────────────────────────────────
    # Step 6: Generate PM report
    # ─────────────────────────────────────────
    print("\n\n📄 Generating PM report...")
    report = generate_report(
        aggregated_scores=aggregated,
        bias_results=all_results.get("bias_results", {}),
        ab_results=ab_results
    )
    
    # ─────────────────────────────────────────
    # Step 7: Save all results
    # ─────────────────────────────────────────
    save_results(all_results)
    
    print("\n" + "="*60)
    print("  ✅ EVALUATION COMPLETE")
    print("="*60)
    print(f"\n  📊 Results: {RESULTS_PATH}")
    print(f"  📄 PM Report: data/pm_report.md")
    print(f"\n  🚀 Launch dashboard:")
    print(f"     streamlit run dashboard/app.py")
    print("\n" + "="*60)
    
    return all_results

if __name__ == "__main__":
    # Parse simple flags
    skip_bias = "--skip-bias" in sys.argv
    quick = "--quick" in sys.argv
    ab_runs = 1 if quick else 2
    
    if quick:
        print("⚡ Quick mode: reduced A/B runs, bias analysis included")
    
    run_suite(skip_bias=skip_bias, ab_runs=ab_runs)
