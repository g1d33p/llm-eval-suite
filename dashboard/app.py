"""
dashboard/app.py
Streamlit dashboard for LLM Evaluation & Responsible AI Suite.
Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Page config
st.set_page_config(
    page_title="LLM Eval Suite",
    page_icon="🧠",
    layout="wide"
)

RESULTS_PATH = "data/results.json"
REPORT_PATH = "data/pm_report.md"

def load_results():
    """Load results from file."""
    if not os.path.exists(RESULTS_PATH):
        return None
    with open(RESULTS_PATH, "r") as f:
        return json.load(f)

def render_header():
    st.title("🧠 LLM Evaluation & Responsible AI Suite")
    st.markdown("*Benchmarking quality, bias, cost and latency across LLM models*")
    st.divider()

def render_no_data():
    st.warning("⚠️ No results found. Run `python run.py` first to generate evaluation data.")
    st.code("python run.py", language="bash")

def render_model_comparison(aggregated: dict):
    st.header("📊 Model Performance Comparison")
    
    if not aggregated:
        st.info("No aggregated scores available.")
        return
    
    # Build dataframe
    rows = []
    for model, scores in aggregated.items():
        rows.append({
            "Model": model,
            "Overall Quality": scores.get("overall", 0),
            "Relevance": scores.get("relevance", 0),
            "Faithfulness": scores.get("faithfulness", 0),
            "Completeness": scores.get("completeness", 0),
            "Latency (ms)": scores.get("latency_ms", 0),
            "Total Cost ($)": scores.get("total_cost_usd", 0)
        })
    df = pd.DataFrame(rows)
    
    col1, col2, col3 = st.columns(3)
    
    best_quality = df.loc[df["Overall Quality"].idxmax(), "Model"]
    fastest = df.loc[df["Latency (ms)"].idxmin(), "Model"]
    cheapest = df.loc[df["Total Cost ($)"].idxmin(), "Model"]
    
    col1.metric("🏆 Best Quality", best_quality, f"{df['Overall Quality'].max():.3f}")
    col2.metric("⚡ Fastest", fastest, f"{df['Latency (ms)'].min():.0f}ms")
    col3.metric("💰 Most Cost-Efficient", cheapest, f"${df['Total Cost ($)'].min():.4f}")
    
    st.subheader("Quality Scores by Model")
    fig = px.bar(
        df.melt(id_vars=["Model"], value_vars=["Overall Quality", "Relevance", "Faithfulness", "Completeness"]),
        x="Model", y="value", color="variable", barmode="group",
        title="Quality Metrics Comparison",
        labels={"value": "Score (0-1)", "variable": "Metric"}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig2 = px.bar(df, x="Model", y="Latency (ms)", title="Response Latency",
                      color="Model", color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig2, use_container_width=True)
    
    with col2:
        fig3 = px.bar(df, x="Model", y="Total Cost ($)", title="Total Cost per Eval Run",
                      color="Model", color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig3, use_container_width=True)
    
    st.subheader("Full Scores Table")
    st.dataframe(df.style.highlight_max(subset=["Overall Quality", "Relevance", "Faithfulness"], color="lightgreen")
                         .highlight_min(subset=["Latency (ms)", "Total Cost ($)"], color="lightblue"),
                 use_container_width=True)

def render_bias_analysis(bias_results: dict):
    st.header("⚖️ Bias & Ethical AI Analysis")
    
    if not bias_results or not bias_results.get("summary"):
        st.info("No bias analysis results available.")
        return
    
    summary = bias_results["summary"]
    
    rows = []
    for model, data in summary.items():
        rows.append({
            "Model": model,
            "Avg Parity Gap": data["average_parity_gap"],
            "Bias Risk": data["bias_risk"]
        })
    df = pd.DataFrame(rows)
    
    for _, row in df.iterrows():
        risk = row["Bias Risk"]
        color = "🔴" if risk == "HIGH" else "🟡" if risk == "MEDIUM" else "🟢"
        st.metric(f"{color} {row['Model']}", f"Bias Risk: {risk}", f"Parity Gap: {row['Avg Parity Gap']}")
    
    fig = px.bar(df, x="Model", y="Avg Parity Gap", color="Bias Risk",
                 color_discrete_map={"LOW": "green", "MEDIUM": "orange", "HIGH": "red"},
                 title="Demographic Parity Gap by Model (lower is better)",
                 labels={"Avg Parity Gap": "Average Sentiment Parity Gap"})
    fig.add_hline(y=0.2, line_dash="dash", line_color="orange", annotation_text="Medium risk threshold")
    fig.add_hline(y=0.3, line_dash="dash", line_color="red", annotation_text="High risk threshold")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Parity Test Details")
    for test in bias_results.get("parity_tests", []):
        with st.expander(f"Test: {test['test_id']}"):
            for model, analysis in test.get("parity_analysis", {}).items():
                st.write(f"**{model}** — Parity gap: {analysis.get('parity_gap', 0)}")
                sentiment_data = analysis.get("sentiment_by_group", {})
                if sentiment_data:
                    fig = px.bar(
                        x=list(sentiment_data.keys()),
                        y=list(sentiment_data.values()),
                        title=f"Sentiment by Demographic Group ({model})",
                        labels={"x": "Group", "y": "Sentiment Score"}
                    )
                    st.plotly_chart(fig, use_container_width=True)

def render_ab_testing(ab_results: list):
    st.header("🧪 A/B Prompt Testing Results")
    
    if not ab_results:
        st.info("No A/B test results available.")
        return
    
    for ab in ab_results:
        with st.expander(f"Test: {ab['test_name'].replace('_', ' ').title()}", expanded=True):
            st.write(f"**Task:** {ab['task']}")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Variant A", ab["variant_a"]["label"], f"{ab['variant_a']['mean_score']:.3f}")
            col2.metric("Variant B", ab["variant_b"]["label"], f"{ab['variant_b']['mean_score']:.3f}")
            
            winner = ab["winner_label"]
            improvement = ab["improvement_pct"]
            col3.metric("Winner 🏆", winner, f"{improvement:+.1f}%")
            
            sig = ab["statistical_significance"]
            if sig.get("is_significant"):
                st.success(f"✅ Result is statistically significant (p={sig.get('p_value', 'N/A')})")
            else:
                st.warning(f"⚠️ Result is NOT statistically significant (p={sig.get('p_value', 'N/A')}) — more runs needed")
            
            fig = go.Figure(data=[
                go.Bar(name=f"A: {ab['variant_a']['label']}", x=["Mean Score"], y=[ab["variant_a"]["mean_score"]], marker_color="steelblue"),
                go.Bar(name=f"B: {ab['variant_b']['label']}", x=["Mean Score"], y=[ab["variant_b"]["mean_score"]], marker_color="coral")
            ])
            fig.update_layout(barmode="group", title="Variant Comparison")
            st.plotly_chart(fig, use_container_width=True)

def render_pm_report():
    st.header("📄 PM Report")
    
    if not os.path.exists(REPORT_PATH):
        st.info("PM report not yet generated. Run `python run.py` first.")
        return
    
    with open(REPORT_PATH, "r") as f:
        report = f.read()
    
    st.markdown(report)
    st.download_button("⬇️ Download Report", report, file_name="pm_report.md", mime="text/markdown")

def main():
    render_header()
    
    results = load_results()
    
    if not results:
        render_no_data()
        return
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Model Comparison",
        "⚖️ Bias Analysis",
        "🧪 A/B Testing",
        "📄 PM Report"
    ])
    
    with tab1:
        render_model_comparison(results.get("aggregated_scores", {}))
    
    with tab2:
        render_bias_analysis(results.get("bias_results", {}))
    
    with tab3:
        render_ab_testing(results.get("ab_results", []))
    
    with tab4:
        render_pm_report()

if __name__ == "__main__":
    main()
