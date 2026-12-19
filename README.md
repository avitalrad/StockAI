# StockAI

**AI Agent for Inventory Management and Replenishment Decisions** (Project 6 — LLM Course, Ariel University).

StockAI is an intelligent decision-support agent designed to help managers monitor inventory levels, analyze demand patterns, evaluate stockout risks, and generate data-backed replenishment and reorder recommendations.

## Team
- **Avital Radziner** (`avitalrad`)
- **Itai Yona** (`yona25`)
- **Eylon Oren** (`Eylon18`)

## Agent Overview & Architecture
The agent operates in a structured loop combining a Large Language Model (LLM) with dedicated analytical tools:
1. **User Query:** Natural-language questions regarding stock levels, demand forecasts, or reorder decisions.
2. **Reasoning & Planning:** The LLM interprets the request, identifies required metrics, and selects the appropriate tool(s).
3. **Tool Execution:** Python-based tools query inventory data, compute replenishment metrics (e.g., reorder points, safety stock, order quantities), and return structured outputs.
4. **Synthesis & Response:** The agent aggregates tool results into a clear, actionable recommendation with supporting rationale.

## Tools & Capabilities
> *Note: Specific tool names and schemas will be updated as the notebooks are finalized.*
- **Inventory Status Checker:** Retrieves current stock on hand, open orders, and lead times per SKU.
- **Demand & Forecast Analyzer:** Evaluates historical consumption and demand variability.
- **Replenishment Calculator:** Computes reorder points (ROP), safety stock, and recommended order quantities.
- **Evaluation Harness:** Automated verification of agent responses against a benchmark question set.

## Repository Structure
- `README.md` — Project overview, architecture, tools, and setup instructions.
- `.gitignore` — Excludes local secrets (`.env`), cache files, and temporary outputs.
- `מודלי שפה.ipynb` — Main notebook: LLM connection, agent loop, and tool verification.
- `agent_evaluation..ipynb` — Evaluation harness for testing and scoring agent answers.
- `evaluation_questions.csv` — Benchmark dataset of inventory and replenishment questions.

## Setup & Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/avitalrad/StockAI.git](https://github.com/avitalrad/StockAI.git)
   cd StockAI
