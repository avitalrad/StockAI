# StockAI Architecture

```mermaid
flowchart TD
    User["Warehouse manager"] -->|Question in Hebrew| App["Streamlit app<br/>app.py"]
    App -->|Question and chat history| Agent["Agent loop<br/>agent.py, up to 6 rounds"]
    Agent <-->|Messages and tool calls| Model["Language model on Groq<br/>GPT-OSS-120B or GPT-OSS-20B"]

    subgraph Tools["Tools: Python functions"]
        T1["get_stock<br/>Stock on hand and open orders"]
        T2["get_demand_stats<br/>Mean and deviation of past demand"]
        T3["inventory_policy<br/>Safety stock, ROP, EOQ, order decision"]
        T4["draft_purchase_request<br/>Draft that waits for approval"]
    end

    Agent <-->|Arguments and results| Tools
    Tools --> Data[("CSV files<br/>items, stock, demand")]
    Agent -->|Checked answer| App
    App -->|Draft| Approval{"User approves?"}
    Approval -->|Yes| Saved["Draft saved to CSV"]
    Approval -->|No| Cancelled["Draft cancelled"]
```

## How it works

1. The model chooses which tool to run. Python does all the calculations.
2. The agent runs the tool and returns the result to the model. The loop stops when there is a final answer, an error, or after 6 rounds.
3. Before an answer is shown, the code checks its figures against the tool results.
4. A purchase draft is saved only after the user approves it. The agent cannot approve it.

StockAI does not forecast demand.
