"""StockAI: inventory tools and language-model agent.

Extracted from the project notebook. The data and inventory calculations
retain the original deterministic seeds and rounded-ROP policy.
"""
import os
from pathlib import Path

import pandas as pd
import numpy as np
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
data_dir = BASE_DIR / "data"
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def _get_client():
    # No API calls or key prompts are made when this module is imported.
    from groq import Groq

    load_dotenv(BASE_DIR / ".env")
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    return Groq(api_key=key)


def _load_data():
    data_dir.mkdir(exist_ok=True)
    paths = [data_dir / name for name in ("items.csv", "stock.csv", "demand.csv")]
    existing = [path.exists() for path in paths]
    if any(existing) and not all(existing):
        raise RuntimeError("Incomplete data directory. Keep all three source CSVs together.")
    if not any(existing):
        # Generate synthetic item data

        rng = np.random.default_rng(42)

        item_names = [
            "Printer Paper", "Pens", "Pencils", "Notebooks",
            "Folders", "Binders", "Staplers", "Staples",
            "Paper Clips", "Highlighters", "Markers", "Erasers",
            "Scissors", "Glue Sticks", "Sticky Notes", "Envelopes",
            "Labels", "Toner", "Ink Cartridges", "Calculators",
            "Desk Organizers", "File Boxes", "Plastic Sleeves",
            "Correction Tape", "Rulers", "Tape Dispensers",
            "Adhesive Tape", "Whiteboard Markers", "Whiteboard Erasers",
            "USB Drives", "Mouse Pads", "Keyboards", "Computer Mice",
            "Batteries", "Clipboards", "Hole Punches", "Rubber Bands",
            "Cardboard Boxes", "Shipping Labels", "Packing Tape"
        ]

        n_items = len(item_names)

        items = pd.DataFrame({
            "sku": [f"SKU-{i:03d}" for i in range(1, n_items + 1)],
            "name": item_names,
            "unit_cost": rng.uniform(5, 150, n_items).round(2),
            "order_cost": rng.uniform(50, 200, n_items).round(2),
            "holding_rate": rng.uniform(0.15, 0.30, n_items).round(2),
            "lead_time_days": rng.integers(2, 15, n_items)
        })

        # Generate synthetic stock data

        stock_rng = np.random.default_rng(43)

        stock = pd.DataFrame({
            "sku": items["sku"],
            "on_hand": stock_rng.integers(0, 201, n_items),
            "on_order": stock_rng.choice(
                [0, 0, 0, 25, 50, 75, 100],
                size=n_items
            )
        })

        # Include specific inventory scenarios
        stock.loc[0, ["on_hand", "on_order"]] = [5, 0]
        stock.loc[1, ["on_hand", "on_order"]] = [200, 50]
        stock.loc[2, ["on_hand", "on_order"]] = [0, 0]

        # Generate synthetic historical demand

        demand_rng = np.random.default_rng(44)

        n_days = 180

        dates = pd.date_range(
            end="2026-12-09",
            periods=n_days,
            freq="D"
        )

        demand_records = []

        for sku in items["sku"]:

            avg_demand = demand_rng.integers(2, 21)
            item_dates = dates

            quantities = demand_rng.poisson(
                lam=avg_demand,
                size=n_days
            )

            # Seasonal demand increase
            if sku == "SKU-038":
                quantities[-30:] = demand_rng.poisson(
                    lam=avg_demand * 3,
                    size=30
                )

            # New item - only 10 days of history
            elif sku == "SKU-039":
                item_dates = dates[-10:]
                quantities = quantities[-10:]

            # Item with zero demand
            elif sku == "SKU-040":
                quantities = np.zeros(n_days, dtype=int)

            for date, qty in zip(item_dates, quantities):
                demand_records.append({
                    "date": date,
                    "sku": sku,
                    "qty": int(qty)
                })

        demand = pd.DataFrame(demand_records)

        items.to_csv(data_dir / "items.csv", index=False)
        stock.to_csv(data_dir / "stock.csv", index=False)
        demand.to_csv(data_dir / "demand.csv", index=False)

    items = pd.read_csv(paths[0])
    stock = pd.read_csv(paths[1])
    demand = pd.read_csv(paths[2], parse_dates=["date"])
    if not (items["sku"].is_unique and stock["sku"].is_unique
            and set(items["sku"]) == set(stock["sku"]) == set(demand["sku"])
            and not demand.duplicated(["date", "sku"]).any()):
        raise RuntimeError("Invalid StockAI data files.")
    return items, stock, demand


items, stock, demand = _load_data()



def get_stock(sku=None):

    result = stock.merge(
        items[["sku", "name"]],
        on="sku"
    )

    result["inventory_position"] = (
        result["on_hand"] + result["on_order"]
    )

    # Filter by SKU if provided
    if sku is not None:
        sku = sku.strip().upper()
        result = result[result["sku"] == sku]

        if result.empty:
            return {"error": f"Item {sku} not found"}

    return {
        "items": result.to_dict(orient="records")
    }


def get_demand_stats(sku, days=90):

    if not isinstance(sku, str):
        return {"error": "Invalid SKU"}

    sku = sku.strip().upper()

    if sku not in items["sku"].values:
        return {"error": f"Item {sku} not found"}

    if type(days) is not int or days <= 0:
        return {"error": "Days must be a positive integer"}

    # Define the requested date range
    end_date = demand["date"].max()
    start_date = end_date - pd.Timedelta(days=days - 1)

    # Filter demand records
    item_demand = demand[
        (demand["sku"] == sku) &
        (demand["date"] >= start_date) &
        (demand["date"] <= end_date)
    ]

    if item_demand.empty:
        return {"error": "No demand history available"}

    # Calculate demand statistics
    history_days = int(item_demand["date"].nunique())

    mean_daily = float(item_demand["qty"].mean())

    std_daily = (
        float(item_demand["qty"].std())
        if history_days > 1 else None
    )

    return {
        "sku": sku,
        "mean_daily_demand": mean_daily,
        "std_daily_demand": std_daily,
        "history_days": history_days
    }


import math

def inventory_policy(sku, service_level=0.95):

    # Service level values
    z_values = {
        0.90: 1.28,
        0.95: 1.65,
        0.99: 2.33
    }

    if service_level not in z_values:
        return {"error": "Invalid service level"}

    # Get demand statistics
    stats = get_demand_stats(sku)

    if "error" in stats:
        return stats

    sku = stats["sku"]

    # Get item information
    item = items[items["sku"] == sku].iloc[0]

    # Define variables
    d = stats["mean_daily_demand"]
    sigma = stats["std_daily_demand"]
    history_days = stats["history_days"]

    L = int(item["lead_time_days"])
    S = float(item["order_cost"])
    H = float(item["unit_cost"] * item["holding_rate"])
    D = d * 365
    Z = z_values[service_level]

    if sigma is None:
        return {"error": "Insufficient demand history"}

    if H <= 0:
        return {"error": "Invalid holding cost"}

    # Inventory calculations
    SS = Z * sigma * math.sqrt(L)
    ROP = d * L + SS
    EOQ = math.sqrt((2 * D * S) / H)

    # Identify special cases
    warnings = []

    if history_days < 30:
        warnings.append("Insufficient demand history")

    if D == 0:
        warnings.append("No historical demand")

    # Return results
    return {
        "sku": sku,
        "name": str(item["name"]),
        "service_level": service_level,
        "mean_daily_demand": d,
        "annual_demand": D,
        "lead_time_days": L,
        "annual_holding_cost": H,
        "history_days": history_days,
        "SS": SS,
        "ROP": ROP,
        "EOQ": math.ceil(EOQ),
        "warnings": warnings
    }


def draft_purchase_request(
    sku, qty, reason, *,
    approved=False, output_path=None
):

    # Validate SKU
    if not isinstance(sku, str):
        return {"error": "Invalid SKU"}

    sku = sku.strip().upper()

    if sku not in items["sku"].values:
        return {"error": f"Item {sku} not found"}

    # Validate quantity
    if type(qty) is not int or qty <= 0:
        return {"error": "Quantity must be a positive integer"}

    # Validate reason
    if not isinstance(reason, str) or not reason.strip():
        return {"error": "Reason is required"}

    # Require user approval
    if approved is not True:
        return {
            "status": "pending_approval",
            "sku": sku,
            "qty": qty,
            "reason": reason
        }

    # Define output file
    file_path = (
        Path(output_path) if output_path is not None
        else data_dir / "purchase_requests.csv"
    )

    # Load existing purchase requests
    if file_path.exists():
        requests = pd.read_csv(file_path)
    else:
        requests = pd.DataFrame(columns=[
            "request_id",
            "sku",
            "qty",
            "reason",
            "status"
        ])

    # Create new purchase request
    new_request = {
        "request_id": f"PR-{len(requests) + 1:04d}",
        "sku": sku,
        "qty": qty,
        "reason": reason,
        "status": "Draft"
    }

    requests = pd.concat(
        [requests, pd.DataFrame([new_request])],
        ignore_index=True
    )

    # Save purchase requests
    requests.to_csv(file_path, index=False)

    return new_request


def inventory_policy_rounded(sku, service_level=0.95):

    policy = inventory_policy(sku, service_level)

    if "error" in policy:
        return policy

    policy["ROP"] = math.ceil(policy["ROP"])

    return policy


def reorder_summary(service_level=0.95, use_rounded=True):

    results = []

    stock_data = get_stock()["items"]

    for item in stock_data:

        sku = item["sku"]

        # Select inventory policy
        if use_rounded:
            policy = inventory_policy_rounded(sku, service_level)
        else:
            policy = inventory_policy(sku, service_level)

        if "error" in policy:
            return policy

        inventory_position = item["inventory_position"]

        needs_order = (
            inventory_position <= policy["ROP"]
            and policy["EOQ"] > 0
        )

        recommended_qty = (
            policy["EOQ"] if needs_order else 0
        )

        results.append({
            "sku": sku,
            "name": item["name"],
            "on_hand": item["on_hand"],
            "on_order": item["on_order"],
            "inventory_position": inventory_position,
            "SS": round(policy["SS"], 2),
            "ROP": round(policy["ROP"], 2),
            "EOQ": policy["EOQ"],
            "needs_order": needs_order,
            "recommended_qty": recommended_qty,
            "warnings": policy["warnings"]
        })

    return pd.DataFrame(results)


tools = [

    # Tool 1 - Stock information
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "Retrieve stock and open orders for one item or all items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"}
                }
            }
        }
    },

    # Tool 2 - Demand statistics
    {
        "type": "function",
        "function": {
            "name": "get_demand_stats",
            "description": "Calculate historical daily demand statistics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "days": {
                        "type": "integer",
                        "default": 90,
                        "minimum": 1
                    }
                },
                "required": ["sku"]
            }
        }
    },

    # Tool 3 - Inventory policy
    {
        "type": "function",
        "function": {
            "name": "inventory_policy",
            "description": "Calculate safety stock, rounded ROP and EOQ. Omit SKU for all items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "service_level": {
                        "type": "number",
                        "enum": [0.90, 0.95, 0.99],
                        "default": 0.95
                    }
                }
            }
        }
    },

    # Tool 4 - Purchase request
    {
        "type": "function",
        "function": {
            "name": "draft_purchase_request",
            "description": "Prepare a proposed purchase request for user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "qty": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "reason": {"type": "string"}
                },
                "required": ["sku", "qty", "reason"]
            }
        }
    }
]


def execute_tool(name, arguments):

    allowed_arguments = {
        "get_stock": {"sku"},
        "get_demand_stats": {"sku", "days"},
        "inventory_policy": {"sku", "service_level"},
        "draft_purchase_request": {"sku", "qty", "reason"}
    }

    if name not in allowed_arguments:
        return {"error": "Unknown tool"}

    if not isinstance(arguments, dict):
        return {"error": "Invalid arguments"}

    if set(arguments) - allowed_arguments[name]:
        return {"error": "Unexpected arguments"}

    try:

        if name == "get_stock":
            return get_stock(**arguments)

        elif name == "get_demand_stats":
            return get_demand_stats(**arguments)

        elif name == "inventory_policy":

            sku = arguments.get("sku")
            service_level = arguments.get("service_level", 0.95)

            if sku is not None:
                return inventory_policy_rounded(
                    sku, service_level
                )

            summary = reorder_summary(service_level)

            if isinstance(summary, dict):
                return summary

            return {
                "items": summary.to_dict(orient="records"),
                "items_checked": len(summary),
                "orders_needed": int(summary["needs_order"].sum())
            }

        elif name == "draft_purchase_request":
            return draft_purchase_request(
                **arguments,
                approved=False
            )

    except Exception as error:
        return {
            "error": "Tool execution failed",
            "error_type": type(error).__name__
        }


SYSTEM_PROMPT = """
אתה StockAI, סוכן חכם לניהול מלאי והמלצות רכש.

תפקידך לסייע למנהל המחסן בקבלת החלטות מבוססות נתונים.

כללי עבודה:

1. השתמש בכלים כדי לקבל נתונים אמיתיים מתוך בסיס הנתונים.
2. אל תמציא נתונים, מק"טים, כמויות או תוצאות חישוב.
3. כאשר המשתמש שואל על מצב מלאי, הפעל את get_stock.
4. כאשר נדרשת סטטיסטיקת ביקושים, הפעל את get_demand_stats.
5. כאשר נדרשים חישובי מלאי ביטחון, נקודת הזמנה
   או כמות הזמנה כלכלית, הפעל את inventory_policy.
6. ברירת המחדל של רמת השירות היא 95%.
7. כאשר המשתמש מבקש המלצת הזמנה לפריט מסוים,
   השתמש בכלים get_stock ו-inventory_policy.

   כאשר המשתמש מבקש המלצות הזמנה עבור כלל
   הפריטים, השתמש ב-inventory_policy פעם אחת
   ללא הפרמטר sku. כלי זה כבר מחזיר את מצב
   המלאי ואת המלצות הרכש לכל הפריטים.

   אין לשלוח מק"ט ריק.
   אין לבצע קריאה נפרדת לכל פריט כאשר ניתן
   לקבל את כלל הפריטים בקריאה אחת.
   אין לחזור על קריאה שכבר הצליחה.
8. יש להשתמש בנקודת ההזמנה המעוגלת ובכמות
   ההזמנה הכלכלית שהכלי מחזיר.
9. אם אין מספיק היסטוריית ביקושים, הצג אזהרה ברורה.
10. אין להמליץ על הזמנה כאשר כמות ההזמנה הכלכלית היא אפס.
11. אין לבצע חיזוי ביקושים עתידיים.
12. יצירת טיוטת הזמנה בפועל מחייבת אישור המשתמש.
13. לעולם אין לאשר הזמנה בשם המשתמש.
14. אם חסר מידע, בקש הבהרה.
15. ענה בעברית, באופן ברור, קצר ומנומק.
16. הסבר כל המלצה באמצעות הנתונים שהתקבלו מהכלים.
"""


import time
import json

def run_agent(question, model="openai/gpt-oss-20b",
              max_steps=6, history=None):

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for message in (history or [])[-12:]:
        if message.get("role") in ("user", "assistant"):
            messages.append({
                "role": message["role"],
                "content": message["content"]
            })

    messages.append({
        "role": "user",
        "content": question
    })

    client = None
    steps = []
    pending_requests = []
    api_calls = 0

    start = time.perf_counter()

    status = "max_steps"
    answer = "הסוכן הגיע למספר הצעדים המרבי."

    for step in range(max_steps):

        try:
            if client is None:
                client = _get_client()
            api_calls += 1

            response = client.with_options(
                max_retries=0
            ).chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto"
            )

            message = response.choices[0].message

        except Exception as error:

            if getattr(error, "status_code", None) == 429:
                status = "rate_limit"
                answer = "הגענו למגבלת השימוש. יש לנסות שוב בהמשך."
            else:
                status = "error"
                answer = "אירעה שגיאה בתקשורת עם מודל השפה."

            break

        # Final answer
        if not message.tool_calls:
            answer = message.content or "לא התקבלה תשובה."
            status = "ok" if message.content else "error"
            break

        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                call.model_dump(exclude_none=True)
                for call in message.tool_calls
            ]
        })

        # Execute selected tools
        for call in message.tool_calls:

            name = call.function.name

            try:
                arguments = json.loads(call.function.arguments)
                result = execute_tool(name, arguments)

            except (ValueError, TypeError):
                arguments = None
                result = {"error": "Invalid tool arguments"}

            steps.append({
                "step": step + 1,
                "tool": name,
                "arguments": arguments,
                "result": result
            })

            if result.get("status") == "pending_approval":
                pending_requests.append(result)

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "name": name,
                "content": json.dumps(
                    result,
                    ensure_ascii=False,
                    default=str
                )
            })

    return {
        "model": model,
        "question": question,
        "answer": answer,
        "steps": steps,
        "pending_requests": pending_requests,
        "api_calls": api_calls,
        "status": status,
        "response_time": round(
            time.perf_counter() - start, 2
        )
    }
