# LLM Evaluation & Responsible AI Suite

A portfolio project demonstrating AI PM skills across model evaluation, bias detection, A/B prompt testing, cost/latency benchmarking, and monitoring — all in one unified suite.

---

## What This Project Does

| Component | What it measures | Resume gap it fills |
|-----------|-----------------|---------------------|
| Multi-model benchmarker | Latency, cost, token count across Ollama + Gemini | Cloud + cost optimization |
| Eval harness | Relevance, faithfulness, completeness, groundedness | Model evaluation |
| Bias detector | Demographic parity gaps, toxicity, stereotypes | Ethical AI |
| A/B prompt tester | Statistical significance of prompt variants | A/B testing |
| Streamlit dashboard | Live visualization of all metrics | Monitoring |
| PM report generator | Plain English recommendations | PM judgment |

---

## Setup (One Time)

### Step 1 — Clone / navigate to project
```bash
cd llm-eval-suite
```

### Step 2 — Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

> Note: First install may take 3-5 minutes due to torch and transformers.

### Step 4 — Add your Gemini API key
Open `.env` and replace `your_gemini_api_key_here` with your actual key:
```
GEMINI_API_KEY=paste_your_key_here
```

Get a free key at: https://aistudio.google.com

### Step 5 — Make sure Ollama is running
```bash
ollama serve
```

In a new terminal, pull the model if you haven't already:
```bash
ollama pull llama3
```

To check which models you have:
```bash
ollama list
```

> If you don't have llama3, you can use any model you have. Just update `OLLAMA_MODEL` in `.env` to match.

---

## Running the Suite

### Full run (recommended first time)
```bash
python run.py
```
Takes approximately 15-25 minutes depending on your machine.

### Quick run (faster, fewer A/B iterations)
```bash
python run.py --quick
```
Takes approximately 10-15 minutes.

### Skip bias analysis (fastest)
```bash
python run.py --skip-bias
```
Takes approximately 8-12 minutes.

---

## Viewing the Dashboard

After `run.py` completes:
```bash
streamlit run dashboard/app.py
```

Opens at: http://localhost:8501

Dashboard has 4 tabs:
- **Model Comparison** — quality, latency, cost charts
- **Bias Analysis** — parity gap visualization
- **A/B Testing** — prompt variant comparison
- **PM Report** — full markdown report with recommendations

---

## Project Structure

```
llm-eval-suite/
├── README.md               ← You are here
├── requirements.txt        ← All dependencies
├── .env                    ← Your API keys (never commit this)
├── run.py                  ← Single entry point
├── data/
│   ├── golden_set.json     ← 10 test Q&A pairs
│   ├── results.json        ← Generated after run.py
│   └── pm_report.md        ← Generated after run.py
├── src/
│   ├── benchmarker.py      ← Ollama + Gemini query router
│   ├── evaluator.py        ← Quality scoring (relevance, faithfulness, etc.)
│   ├── bias_detector.py    ← Toxicity + demographic parity
│   ├── ab_tester.py        ← Prompt A/B framework + t-test
│   └── report_generator.py ← PM report in markdown
└── dashboard/
    └── app.py              ← Streamlit dashboard
```

---

## Troubleshooting

**Ollama connection error**
```
Make sure Ollama is running: ollama serve
Check it's on port 11434: curl http://localhost:11434
```

**Gemini API error**
```
Double check your key in .env
Make sure there are no spaces around the = sign
```

**Module not found**
```
Make sure your venv is activated: source venv/bin/activate
Re-run: pip install -r requirements.txt
```

**Detoxify slow on first run**
```
It downloads a model (~500MB) on first use. Normal behavior.
Subsequent runs are faster.
```

**Wrong Ollama model**
```
Check available models: ollama list
Update OLLAMA_MODEL in .env to match your model name exactly
```

---

## How to Present This in Interviews

**What you built:** An end-to-end LLM evaluation suite that benchmarks model quality, detects demographic bias, runs statistically significant A/B prompt tests, and generates PM recommendations — deployed with a live Streamlit dashboard.

**Key metrics to highlight:**
- Evaluated X models across Y quality dimensions
- Detected parity gaps across Z demographic test scenarios
- Identified statistically significant prompt improvements of X%
- Recommended model reduced cost by X% while maintaining quality threshold

---

## Tech Stack

| Tool | Purpose | Cost |
|------|---------|------|
| Ollama | Local LLM inference | Free |
| Gemini Flash API | Cloud LLM | Free tier |
| VADER | Sentiment analysis | Free |
| Detoxify | Toxicity detection | Free |
| scipy | Statistical testing | Free |
| Streamlit | Dashboard | Free |
| Plotly | Charts | Free |
| Python 3.12 | Everything | Free |

**Total cost: $0**
