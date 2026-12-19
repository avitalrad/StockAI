\# StockAI — Architecture Diagram



```mermaid

flowchart TD

&#x20;   User\["User / Inventory Manager\\n(Natural Language Query)"] --> Agent\["StockAI Agent\\n(LLM Reasoning \& Planning Loop)"]



&#x20;   subgraph Tools\["Analytical Tools (Python)"]

&#x20;       T1\["Inventory Status Checker\\n(Stock on hand, open orders, lead times)"]

&#x20;       T2\["Demand \& Forecast Analyzer\\n(Consumption trends \& variability)"]

&#x20;       T3\["Replenishment Calculator\\n(ROP, safety stock, order quantities)"]

&#x20;   end



&#x20;   Agent -->|Selects tool \& parameters| T1

&#x20;   Agent -->|Selects tool \& parameters| T2

&#x20;   Agent -->|Selects tool \& parameters| T3



&#x20;   T1 -->|Structured output| Agent

&#x20;   T2 -->|Structured output| Agent

&#x20;   T3 -->|Structured output| Agent



&#x20;   Agent --> Response\["Actionable Recommendation\\n(With supporting rationale)"]



&#x20;   subgraph Eval\["Evaluation Harness"]

&#x20;       Q\["evaluation\_questions.csv\\n(Benchmark questions)"] --> E\["agent\_evaluation..ipynb\\n(Scoring \& verification)"]

&#x20;       E -.->|Tests| Agent

&#x20;   end



