# StockAI

**AI Agent for Inventory Management and Replenishment Decisions** (Project 6 — Vibe Coding Course, Ariel University).

StockAI is an intelligent decision-support agent designed to help managers monitor inventory levels, analyze demand patterns, evaluate stockout risks, and generate data-backed replenishment and reorder recommendations.

## Team
- **Avital Radziner** (`avitalrad`)
- **Itai Yona** (`yona25`)
- **Eylon Oren** (`Eylon18`)
- **Ofek Noach**

## Links
- **Landing page:** https://avitalrad.github.io/StockAI/
- **Live app:** https://stockai-ariel.streamlit.app/ (the first load may take a few tens of seconds)
- **Demo video:** [StockAI-demo.mp4](StockAI-demo.mp4) (4 minutes, Hebrew captions, no sound)

## Agent Overview & Architecture
The agent operates in a structured loop combining a Large Language Model (LLM) with dedicated analytical tools:
1. **User Query:** Natural-language questions regarding stock levels, historical demand, or reorder decisions.
2. **Reasoning & Planning:** The LLM interprets the request, identifies required metrics, and selects the appropriate tool(s).
3. **Tool Execution:** Python-based tools query inventory data, compute replenishment metrics (e.g., reorder points, safety stock, order quantities), and return structured outputs.
4. **Synthesis & Response:** The agent aggregates tool results into a clear, actionable recommendation with supporting rationale.

## Tools & Capabilities
- **Inventory Status Checker:** Retrieves current stock on hand, open orders, and lead times per SKU.
- **Demand Analyzer:** Evaluates historical consumption and demand variability. StockAI does not forecast future demand.
- **Replenishment Calculator:** Computes reorder points (ROP), safety stock, and recommended order quantities.
- **Evaluation Harness:** Automated verification of agent responses against a benchmark question set.

## Repository Structure
- `agent.py` — The agent: inventory tools, system prompt, agent loop, structured responses, and answer validation.
- `app.py` — Streamlit application: chat with the agent and approval of purchase drafts.
- `dashboard.py` — Inventory dashboard, shown as a page inside the app.
- `data/` — The synthetic data: `items.csv`, `stock.csv`, and `demand.csv`.
- `evaluation/` — The final model evaluation: notebook, questions, run logs, tables, and charts. See [evaluation/README.md](evaluation/README.md).
- `מודלי שפה.ipynb` — Main notebook: data generation, tool development, LLM connection, and agent loop.
- `agent_evaluation..ipynb` — Early evaluation notebook. The final evaluation is in `evaluation/`.
- `evaluation_questions.csv` — Benchmark dataset of inventory and replenishment questions.
- `input_manifest.json` — SHA-256 hashes of `agent.py` and the data files used in the final evaluation.
- `index.html` — The landing page, built on the [Nerfies](https://github.com/nerfies/nerfies.github.io) template (CC BY-SA 4.0).
- `StockAI-demo.mp4`, `StockAI-demo.jpg` — Demo video shown on the landing page, and its cover image.
- `ARCHITECTURE.md` — [Architecture diagram](ARCHITECTURE.md).
- `CLAUDE.md` — Guidelines for AI coding assistants working on this repository.
- `requirements.txt` — Python dependencies of the app.
- `.env.example` — Template for the local `.env` file.
- `.gitignore` — Excludes local secrets (`.env`), cache files, and temporary outputs.

## Setup & Installation
Requires Python 3.12.

1. Clone the repository and install the dependencies:
   ```bash
   git clone https://github.com/avitalrad/StockAI.git
   cd StockAI
   pip install -r requirements.txt
   ```
2. Set the environment variable as described below.
3. Run the app:
   ```bash
   streamlit run app.py
   ```

### Environment Variables
The chat uses the Groq API and needs a key. The dashboard works without one.

1. Create a `.env` file from the template:
   ```bash
   cp .env.example .env
   ```
   In the Windows Command Prompt, use `copy .env.example .env`.
2. Create a key at [console.groq.com/keys](https://console.groq.com/keys) and set it in `.env`:
   ```
   GROQ_API_KEY=your_key_here
   ```

`.env` is listed in `.gitignore`. Never commit a real key.

## Reproducing the Data
The data in `data/` is synthetic and was generated in [`מודלי שפה.ipynb`](%D7%9E%D7%95%D7%93%D7%9C%D7%99%20%D7%A9%D7%A4%D7%94.ipynb) with fixed seeds. To regenerate it, run these cells in order (numbers are the execution counts shown beside each cell):

| Cell | Creates | Seed |
|---|---|---|
| 1 | Setup and the `data/` folder | 42 |
| 3 | `items.csv` — 40 items | 42 |
| 6 | `stock.csv` — stock on hand and open orders | 43 |
| 9 | `demand.csv` — up to 180 days of daily demand per item | 44 |

The regenerated data was checked and is identical to the data used in the final evaluation.

## Model Evaluation
We tested two models on the same 30 questions. The full package is in [`evaluation/`](evaluation/).

| | GPT-OSS-120B | GPT-OSS-20B |
|---|---|---|
| Correct answers | 29/30 (96.7%) | 28/30 (93.3%) |
| 95% Wilson interval | 83.3%–99.4% | 78.7%–98.2% |
| Average response time | 6.7 s | 12.6 s |
| Weighted score | 97.42 | 84.73 |

GPT-OSS-120B is the default model because it had a higher success rate, a shorter response time, and a higher weighted score. The confidence intervals overlap, so the evaluation does not show a statistically significant difference in success rate. The questions were also used to improve the agent, so this is not an independent generalization test.
