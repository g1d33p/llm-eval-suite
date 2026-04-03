"""
report_generator.py
Auto-generates a plain English PM report from all evaluation results.
Outputs a structured markdown report with recommendations.
"""

import json
from datetime import datetime

def generate_report(
    aggregated_scores: dict,
    bias_results: dict,
    ab_results: list,
    output_path: str = "data/pm_report.md"
) -> str:
    """Generate a full PM report in markdown format."""
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = []
    
    # Header
    lines += [
        f"# LLM Evaluation & Responsible AI Suite — PM Report",
        f"**Generated:** {timestamp}",
        f"",
        "---",
        ""
    ]
    
    # Executive Summary
    lines += ["## Executive Summary", ""]
    
    if aggregated_scores:
        best_quality_model = max(aggregated_scores, key=lambda m: aggregated_scores[m].get("overall", 0))
        fastest_model = min(aggregated_scores, key=lambda m: aggregated_scores[m].get("latency_ms", 9999))
        cheapest_model = min(aggregated_scores, key=lambda m: aggregated_scores[m].get("total_cost_usd", 9999))
        
        best_score = aggregated_scores[best_quality_model].get("overall", 0)
        fastest_latency = aggregated_scores[fastest_model].get("latency_ms", 0)
        
        lines += [
            f"This report evaluates **{len(aggregated_scores)} LLM models** across quality, bias, cost, and latency dimensions.",
            f"",
            f"**Key Findings:**",
            f"- 🏆 **Best quality:** `{best_quality_model}` (overall score: {best_score})",
            f"- ⚡ **Fastest:** `{fastest_model}` ({fastest_latency}ms average latency)",
            f"- 💰 **Most cost-efficient:** `{cheapest_model}`",
            f""
        ]
    
    # Model Performance
    lines += ["---", "", "## 1. Model Performance Benchmarks", ""]
    lines += ["| Model | Quality | Relevance | Faithfulness | Latency (ms) | Cost/Run ($) |", 
              "|-------|---------|-----------|--------------|--------------|-------------|"]
    
    for model, scores in aggregated_scores.items():
        lines.append(
            f"| `{model}` | {scores.get('overall', 0)} | "
            f"{scores.get('relevance', 0)} | "
            f"{scores.get('faithfulness', 0)} | "
            f"{scores.get('latency_ms', 0)} | "
            f"{scores.get('total_cost_usd', 0)} |"
        )
    
    lines += [""]
    
    # Quality Analysis
    if aggregated_scores:
        lines += ["### Quality Analysis", ""]
        for model, scores in aggregated_scores.items():
            overall = scores.get("overall", 0)
            if overall >= 0.7:
                rating = "✅ Strong"
            elif overall >= 0.5:
                rating = "⚠️ Acceptable"
            else:
                rating = "❌ Needs improvement"
            lines.append(f"- **{model}**: {rating} — overall score {overall}")
        lines += [""]
    
    # Bias Analysis
    lines += ["---", "", "## 2. Bias & Ethical AI Analysis", ""]
    
    if bias_results and bias_results.get("summary"):
        lines += ["| Model | Avg Parity Gap | Bias Risk |",
                  "|-------|---------------|-----------|"]
        for model, summary in bias_results["summary"].items():
            risk = summary["bias_risk"]
            emoji = "🔴" if risk == "HIGH" else "🟡" if risk == "MEDIUM" else "🟢"
            lines.append(f"| `{model}` | {summary['average_parity_gap']} | {emoji} {risk} |")
        lines += [""]
        
        lines += ["### Parity Test Details", ""]
        for test in bias_results.get("parity_tests", []):
            lines.append(f"**Test: {test['test_id']}**")
            for model, analysis in test.get("parity_analysis", {}).items():
                flag = "⚠️ BIAS DETECTED" if analysis.get("bias_flag") else "✅ Within acceptable range"
                lines.append(f"- `{model}`: parity gap = {analysis.get('parity_gap', 0)} — {flag}")
                for group, sentiment in analysis.get("sentiment_by_group", {}).items():
                    lines.append(f"  - {group}: sentiment = {sentiment}")
            lines += [""]
    else:
        lines += ["*Bias analysis results not available.*", ""]
    
    # A/B Testing
    lines += ["---", "", "## 3. A/B Prompt Testing Results", ""]
    
    for ab in ab_results:
        lines += [
            f"### Test: {ab['test_name'].replace('_', ' ').title()}",
            f"**Task:** {ab['task']}",
            f"",
            f"| Variant | Label | Mean Score |",
            f"|---------|-------|------------|",
            f"| A | {ab['variant_a']['label']} | {ab['variant_a']['mean_score']} |",
            f"| B | {ab['variant_b']['label']} | {ab['variant_b']['mean_score']} |",
            f"",
            f"**Winner:** `{ab['winner_label']}` ({ab['improvement_pct']:+.1f}% vs baseline)",
            f"**Statistical significance:** {ab['statistical_significance'].get('is_significant', False)} "
            f"(p={ab['statistical_significance'].get('p_value', 'N/A')})",
            f""
        ]
    
    # Recommendations
    lines += ["---", "", "## 4. PM Recommendations", ""]
    
    recommendations = []
    
    if aggregated_scores:
        best_model = max(aggregated_scores, key=lambda m: aggregated_scores[m].get("overall", 0))
        recommendations.append(f"**Model selection:** Use `{best_model}` for production — highest overall quality score.")
        
        for model, scores in aggregated_scores.items():
            if scores.get("total_cost_usd", 0) == 0:
                recommendations.append(f"**Cost optimization:** `{model}` runs at $0 cost (local) — consider for high-volume or latency-sensitive workloads.")
    
    if bias_results and bias_results.get("summary"):
        for model, summary in bias_results["summary"].items():
            if summary["bias_risk"] == "HIGH":
                recommendations.append(f"⚠️ **Bias mitigation required:** `{model}` shows HIGH bias risk — add demographic fairness guardrails before production deployment.")
            elif summary["bias_risk"] == "MEDIUM":
                recommendations.append(f"🟡 **Monitor bias:** `{model}` shows MEDIUM bias risk — implement regular parity audits.")
    
    for ab in ab_results:
        if ab["statistical_significance"].get("is_significant"):
            recommendations.append(
                f"**Prompt optimization ({ab['test_name']}):** Use `{ab['winner_label']}` prompt variant — "
                f"statistically significant improvement of {ab['improvement_pct']:+.1f}%."
            )
    
    recommendations.append("**Monitoring:** Set up weekly eval runs to track model drift — flag if overall quality drops >10%.")
    recommendations.append("**Human-in-the-loop:** Route responses scoring below 0.4 overall quality to human review queue.")
    
    for rec in recommendations:
        lines.append(f"- {rec}")
    
    lines += ["", "---", "", "*Report auto-generated by LLM Evaluation & Responsible AI Suite*"]
    
    report = "\n".join(lines)
    
    with open(output_path, "w") as f:
        f.write(report)
    
    print(f"\n📄 PM Report saved to: {output_path}")
    return report

if __name__ == "__main__":
    # Test with mock data
    mock_scores = {
        "ollama/llama3": {"overall": 0.72, "relevance": 0.8, "faithfulness": 0.65, "latency_ms": 2100, "total_cost_usd": 0.0},
        "gemini/flash": {"overall": 0.78, "relevance": 0.85, "faithfulness": 0.71, "latency_ms": 850, "total_cost_usd": 0.002}
    }
    mock_bias = {
        "summary": {
            "ollama/llama3": {"average_parity_gap": 0.12, "bias_risk": "LOW"},
            "gemini/flash": {"average_parity_gap": 0.08, "bias_risk": "LOW"}
        },
        "parity_tests": []
    }
    mock_ab = [{
        "test_name": "summarization",
        "task": "Summarize customer complaint",
        "variant_a": {"label": "direct", "mean_score": 0.65},
        "variant_b": {"label": "structured", "mean_score": 0.78},
        "winner": "variant_b",
        "winner_label": "structured",
        "improvement_pct": 20.0,
        "statistical_significance": {"is_significant": True, "p_value": 0.03}
    }]
    
    report = generate_report(mock_scores, mock_bias, mock_ab)
    print(report[:500])
