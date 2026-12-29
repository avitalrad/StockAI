# StockAI: guidelines for AI assistants

## Purpose
StockAI is a decision-support agent for warehouse managers (Project 6, Vibe Coding course, Ariel University). It answers questions in Hebrew about stock, historical demand, and reordering, and drafts purchase requests for approval. The data is synthetic.

StockAI does not forecast demand, compare suppliers, or give exact arrival dates. Do not describe it as doing so in code, documentation, or the landing page.

## Code structure
- `agent.py`: data loading, the four tools, system prompt, response schema, answer validation, and the agent loop (`run_agent`).
- `app.py`: Streamlit chat, Hebrew formatting of answers, and purchase draft approval.
- `dashboard.py`: inventory dashboard and purchase draft approval. It calls the functions in `agent.py` directly and does not use the language model.
- `data/`: `items.csv`, `stock.csv`, `demand.csv`. The three files must stay together.
- `evaluation/`: the completed final evaluation. Treat it as a record.
- `index.html`: the landing page, in Hebrew and English, in a single file. It is built on the Nerfies template (CC BY-SA 4.0), so keep the credit and license in the footer.

## Working with the agent
- The model chooses the tool; Python does the calculations. Do not move calculations into the prompt.
- The tools are `get_stock`, `get_demand_stats`, `inventory_policy`, and `draft_purchase_request`. All model calls to them go through `execute_tool`, which rejects unknown tools and unexpected arguments.
- The reorder point is rounded up. An order is needed when stock on hand plus open orders is at or below the reorder point and the EOQ is above zero.
- Supported service levels are 90%, 95%, and 99%. The default is 95%. Pass unsupported values to the tool, which returns an error, and do not replace them silently.
- What-if questions use `hypothetical_position` and never change the actual stock.
- Items with fewer than 30 days of demand history must carry a warning.

## Response structure
- `run_agent` returns a dictionary with `model`, `question`, `answer`, `steps`, `pending_requests`, `api_calls`, `status`, `api_error`, and `response_time`. `answer` is a JSON string.
- The fields of `answer` are defined in `RESPONSE_FORMAT`. `app.py` and the evaluation depend on these names, so do not rename or remove them.
- `validate_grounded_answer` checks that figures in answers written by the model match the tool results. Do not bypass or loosen it.

## No writing without user approval
- `execute_tool` always calls `draft_purchase_request` with `approved=False`. Keep it that way.
- `approved` must not be added to the tool definition the model sees.
- Only the approval buttons in `app.py` and `dashboard.py` may pass `approved=True`.
- The app saves approved drafts to a temporary folder for the session, not to `data/`.

## API keys
- The key is read from `GROQ_API_KEY`, using a local `.env` file based on `.env.example`.
- Never write a real key in code, notebooks, documentation, logs, or commits. Leave `.env.example` empty.
- `.env` and `.streamlit/secrets.toml` are in `.gitignore`. Do not remove them.

## Changing and checking
- Work on a separate branch and open a Pull Request for a group member to review.
- The final evaluation is tied to exact versions of `agent.py` and the data files, by the SHA-256 hashes in `input_manifest.json`. Any change to them, including line endings, means the published results no longer describe the current code. Do not change them without the group's decision.
- Do not rerun the live evaluation (`RUN_LIVE = True`) or edit its logs and results.
- After a change, check that the hashes still match and that the calculations work without an API key:
  ```bash
  python -c "import json,hashlib,pathlib; m=json.load(open('input_manifest.json'))['sha256']; print(all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in m.items()))"
  python -c "import agent; s=agent.reorder_summary(); print(len(s), int(s['needs_order'].sum()))"
  ```
  The expected output is `True`, then `40 11`.
- For interface changes, run `streamlit run app.py` and check both the chat and the dashboard, including that a draft is not saved before approval.
- For landing page changes, check Hebrew and English, desktop and mobile, and every link. Figures on the page must match `evaluation/` and the output of `agent.py`.
