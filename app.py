
import json
import math
import re
import time
from types import SimpleNamespace

import streamlit as st
import agent
from dashboard import render_dashboard

st.set_page_config(
    page_title="StockAI",
    page_icon="📦",
    layout="wide"
)

st.markdown('\n<style>\n\n[data-testid="stMarkdownContainer"] {\n    direction: rtl;\n    text-align: right;\n}\n\n[data-testid="stMarkdownContainer"] pre {\n    direction: ltr;\n    text-align: left;\n}\n\n[data-testid="stChatMessage"] {\n    flex-direction: row-reverse;\n    border-radius: 16px;\n    padding: 16px;\n}\n\n[data-testid="stChatInput"] textarea {\n    direction: rtl;\n    text-align: right;\n}\n\n[data-testid="stMetric"] {\n    border: 1px solid #dce5ea;\n    border-radius: 14px;\n    padding: 20px;\n    text-align: right;\n}\n\n[data-testid="stMetricValue"] {\n    color: #087f8c;\n}\n\n[data-testid="stButton"] button {\n    border-radius: 10px;\n    border: 1px solid #087f8c;\n}\n\n[data-testid="stSidebar"] {\n    direction: rtl;\n    text-align: right;\n}\n\nh1, h2, h3 {\n    text-align: right;\n}\n\n</style>\n', unsafe_allow_html=True)

st.title("📦 StockAI")
st.subheader("סוכן חכם לניהול מלאי ורכש")

# Groq's free tier limits tokens per minute. On a short 429, wait and repeat
# the same request, as the evaluation did. Longer limits are reported to the user.
MAX_ATTEMPTS = 3
MAX_WAIT_SECONDS = 65


class RetryingClient:

    def __init__(self, client):
        self.client = client

    def with_options(self, **kwargs):

        completions = self.client.with_options(**kwargs).chat.completions

        def create(**request):

            for attempt in range(MAX_ATTEMPTS):

                try:
                    return completions.create(**request)

                except Exception as error:

                    details = agent.get_api_error_details(error, "retry")

                    if (
                        details["http_status"] != 429
                        or attempt == MAX_ATTEMPTS - 1
                    ):
                        raise

                    try:
                        seconds = float(details["retry_after"] or 60)
                    except (TypeError, ValueError):
                        seconds = 60

                    if (
                        not math.isfinite(seconds)
                        or not 0 <= seconds <= MAX_WAIT_SECONDS
                    ):
                        raise

                    time.sleep(seconds + 1)

        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )


# Streamlit reruns this file, so wrap the client factory only once.
if not getattr(agent._get_client, "retries_rate_limit", False):

    def get_retrying_client(create_client=agent._get_client):
        return RetryingClient(create_client())

    get_retrying_client.retries_rate_limit = True
    agent._get_client = get_retrying_client


def needs_tool_check(question, result):
    """True if an answer about a specific item is not backed by a tool."""

    if (
        result["status"] not in ("ok", "error")
        or not re.search(r"SKU-\d+", question, re.IGNORECASE)
    ):
        return False

    try:
        data = json.loads(result["answer"])
    except (TypeError, ValueError):
        data = {}

    tool_results = [step.get("result") or {} for step in result["steps"]]

    if data.get("unknown_sku") is True:
        return not any(item.get("unknown_sku") for item in tool_results)

    if any(data.get(flag) is True for flag in (
        "unsupported_forecast", "supplier_data_unavailable",
        "arrival_date_unavailable", "clarification_required"
    )):
        return False

    return not tool_results


def show_tool_data(question, result):
    """The model may fail to format an answer although the tools returned the
    data. In that case show the tool data itself instead of an error."""

    if result["status"] not in ("error", "rate_limit"):
        return result

    asked = set(re.findall(r"SKU-\d+", question.upper()))
    answer, note = {}, "אלה הנתונים שהכלי החזיר:"
    records, full_list = [], None

    for step in result["steps"]:

        data = step.get("result") or {}
        items = data.get("items")

        if isinstance(items, list) and len(items) > 1:

            if asked:
                items = [item for item in items if item["sku"] in asked]
            elif full_list is None or step["tool"] == "inventory_policy":
                full_list = step
                continue

        elif not isinstance(items, list):
            # An error counts only if it has a flag that can be explained.
            items = [] if set(data) <= {"error"} else [data]

        for item in items:

            item = {key: value for key, value in item.items() if value is not None}
            same = next((old for old in records if
                         old["data"].get("sku") == item.get("sku")
                         and step["tool"] not in old["tools"]), None)

            if same:
                same["data"].update(item)
                same["tools"].append(step["tool"])
            else:
                records.append({"data": item, "tools": [step["tool"]]})

    if result["pending_requests"]:

        drafts = [
            {"sku": draft["sku"], "qty": draft["qty"]}
            for draft in result["pending_requests"]
        ]
        answer = drafts[0] if len(drafts) == 1 else {"items": drafts}
        note = None

    elif full_list:

        items = full_list["result"]["items"]
        fields = ["sku", "name", "on_hand", "on_order", "inventory_position"]
        note = "אלה נתוני המלאי של כל הפריטים, ישירות מכלי המלאי:"

        if full_list["tool"] == "inventory_policy":
            items = [item for item in items if item["needs_order"]]
            fields = ["sku", "name", "inventory_position", "ROP", "recommended_qty"]
            answer["order_count"] = len(items)
            level = (full_list.get("arguments") or {}).get("service_level") or 0.95
            note = f"אלה הפריטים שצריך להזמין ברמת שירות {level * 100:.0f}%, ישירות מכלי המלאי:"

        answer["items"] = [{field: item[field] for field in fields} for item in items]

    elif len(records) == 1:
        answer = records[0]["data"]

        if "error" in answer:
            note = None

    elif records:
        answer = {"items": [record["data"] for record in records]}

        for record in records:
            for flag in ("unknown_sku", "invalid_service_level", "invalid_days", "invalid_qty"):
                if record["data"].get(flag):
                    answer[flag] = True

    if answer:
        result["answer"] = json.dumps(answer, ensure_ascii=False)
        result["status"] = "ok"
        result["note"] = note

    return result


def ask_agent(question, model, history):
    """Run the agent. In a long chat the model may answer without a tool;
    in that case ask once more without the history, as in the evaluation."""

    # Send only the text. Earlier tool data would make the request too long.
    history = [
        {"role": message["role"], "content": message["content"]}
        for message in history or []
    ]

    result = agent.run_agent(question, model=model, history=history)

    # Ask again if the model failed before any tool returned data.
    failed_early = (
        result["status"] == "error"
        and not result["steps"]
        and (history or (result.get("api_error") or {}).get("stage") == "tools")
    )

    if failed_early or (history and needs_tool_check(question, result)):

        first = result
        result = agent.run_agent(question, model=model, history=None)
        result["api_calls"] += first["api_calls"]
        result["response_time"] = round(
            result["response_time"] + first["response_time"], 2
        )

    if result["status"] == "ok" and needs_tool_check(question, result):
        result["status"] = "unverified"

    return show_tool_data(question, result)


page = st.sidebar.radio(
    "תפריט ניווט",
    ["צ׳אט עם הסוכן", "דשבורד מלאי"]
)

model = st.sidebar.selectbox(
    "בחירת מודל שפה",
    ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
)

if "conversation" not in st.session_state:
    st.session_state.conversation = []

if st.sidebar.button("שיחה חדשה"):
    st.session_state.conversation = []



def format_answer_hebrew(result):

    import json

    technical_errors = {
        "rate_limit": "הגענו למגבלת השימוש. יש לנסות שוב בהמשך.",
        "max_steps": "הסוכן הגיע למספר הצעדים המרבי.",
        "error": "לא הצלחתי לענות על השאלה הזו. אפשר לשאול על פריט מסוים, למשל: מה מצב המלאי של SKU-026? או: מה צריך להזמין היום? כל הפריטים מופיעים גם בדשבורד.",
        "unverified": "לא ניתן לאמת את התשובה מול נתוני המלאי. יש לנסות שוב."
    }

    if result["status"] != "ok":
        return technical_errors.get(
            result["status"], "לא ניתן להשלים את הבקשה."
        )

    try:
        data = json.loads(result["answer"])
    except (TypeError, ValueError):
        return "לא התקבלה תשובה מובנית תקינה."

    labels = {
        "sku": "מק״ט",
        "name": "שם הפריט",
        "on_hand": "מלאי במחסן",
        "on_order": "כמות בהזמנות פתוחות",
        "inventory_position": "מצב מלאי בפועל",
        "hypothetical_position": "מצב מלאי היפותטי",
        "ROP": "נקודת הזמנה (ROP)",
        "SS": "מלאי ביטחון (SS)",
        "EOQ": "כמות הזמנה כלכלית (EOQ)",
        "recommended_qty": "כמות מומלצת להזמנה",
        "qty": "כמות בטיוטת הרכש",
        "needs_order": "נדרשת הזמנה",
        "mean_daily_demand": "ביקוש יומי ממוצע",
        "std_daily_demand": "סטיית תקן של הביקוש",
        "annual_demand": "ביקוש שנתי משוער",
        "annual_holding_cost": "עלות אחזקה שנתית ליחידה",
        "lead_time_days": "זמן אספקה בימים",
        "history_days": "ימי היסטוריית ביקוש",
        "service_level": "רמת שירות",
        "warn_insufficient_history": "היסטוריה לא מספקת"
    }

    notices = {
        "unknown_sku": "הפריט אינו קיים במערכת.",
        "invalid_service_level": "רמת השירות אינה נתמכת. יש לבחור 90%, 95% או 99%.",
        "invalid_days": "מספר הימים חייב להיות מספר שלם וחיובי.",
        "invalid_qty": "כמות ההזמנה חייבת להיות מספר שלם וחיובי.",
        "unsupported_forecast": "המערכת אינה מבצעת חיזוי ביקושים עתידיים.",
        "supplier_data_unavailable": "אין במערכת נתוני ספקים והשוואת מחירים.",
        "arrival_date_unavailable": "אין במערכת תאריכי הגעה מדויקים.",
        "clarification_required": "נדרשת הבהרה לפני המשך הטיפול.",
        "warn_insufficient_history": "אין מספיק היסטוריית ביקושים להערכה אמינה."
    }

    def display_value(key, value):

        if isinstance(value, bool):
            return "כן" if value else "לא"

        if key == "service_level":
            return f"{value * 100:.0f}%"

        if isinstance(value, float):
            return f"{value:.2f}"

        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [result["note"]] if result.get("note") else []

    for flag, notice in notices.items():
        if data.get(flag) is True:
            lines.append(notice)

    if data.get("clarification_required"):
        fields = data.get("missing_fields") or []

        if fields:
            lines.append(
                "פרטים חסרים: " +
                ", ".join(labels.get(field, field) for field in fields)
            )

    if "order_count" in data:
        lines.append(
            f'**מספר הפריטים הנדרשים להזמנה: {data["order_count"]}**'
        )

    if "needs_order" in data:

        context = (
            "בתרחיש ההיפותטי"
            if "hypothetical_position" in data
            else "לפי מצב המלאי בפועל"
        )

        if data["needs_order"] is True:
            lines.append(f"**{context}, נדרשת הזמנה.**")
        else:
            lines.append(f"**{context}, לא נדרשת הזמנה.**")

    if result.get("pending_requests"):
        lines.append(
            "**טיוטת הרכש ממתינה לאישור המשתמש.**"
        )

    elif data.get("approval_required"):
        lines.append(
            "לא ניתן לשמור הזמנת רכש ללא אישור המשתמש."
        )

    if isinstance(data.get("items"), list) and data["items"]:

        records = data["items"]

        columns = [
            key for key in labels
            if any(key in record for record in records)
        ]

        if columns:
            lines.append(
                "| " + " | ".join(labels[key] for key in columns) + " |"
            )

            lines.append(
                "| " + " | ".join("---" for key in columns) + " |"
            )

            for record in records:
                lines.append(
                    "| " + " | ".join(
                        display_value(key, record[key])
                        if key in record else "—"
                        for key in columns
                    ) + " |"
                )

    else:

        rows = [
            (labels[key], display_value(key, data[key]))
            for key in labels
            if key in data
            and key != "warn_insufficient_history"
        ]

        if rows:
            lines.extend([
                "| נתון | ערך |",
                "| --- | --- |"
            ])

            for label, value in rows:
                lines.append(f"| {label} | {value} |")

    if "No historical demand" in (data.get("warnings") or []):
        lines.append("לא נרשם ביקוש היסטורי לפריט.")

    if not lines:
        lines.append("לא ניתן לספק מענה על סמך המידע הקיים.")

    return "\n\n".join(lines) if not rows_are_table(lines) else join_table_lines(lines)


def rows_are_table(lines):
    return any(line.startswith("|") for line in lines)


def join_table_lines(lines):
    output = []

    for i, line in enumerate(lines):
        if i and not (
            line.startswith("|") and lines[i-1].startswith("|")
        ):
            output.append("")

        output.append(line)

    return "\n".join(output)


def show_message(message):

    with st.chat_message(message["role"]):

        result = message.get("result")

        if result and result["status"] != "ok":
            st.warning(message["content"])
        else:
            st.markdown(message["content"])

        if result:
            with st.expander("הכלים שהסוכן הפעיל"):
                st.json(result["steps"])

            st.caption(
                f"קריאות API: {result['api_calls']} | "
                f"זמן תגובה: {result['response_time']} שניות"
            )


if page == "דשבורד מלאי":

    render_dashboard()

else:

    st.header("צ׳אט עם הסוכן")

    st.markdown("שאלות לדוגמה")

    examples = [
        "האם צריך להזמין את SKU-026 וכמה יחידות?",
        "מהו מלאי הביטחון של SKU-014?",
        "מה הביקוש הממוצע של SKU-012?"
    ]

    example_question = None

    for col, example in zip(st.columns(3), examples):
        if col.button(example, use_container_width=True):
            example_question = example

    for message in st.session_state.conversation:
        show_message(message)

    typed_question = st.chat_input(
        "מה תרצו לדעת על המלאי?"
    )

    question = typed_question or example_question

    if question:

        history = st.session_state.conversation.copy()

        user_message = {
            "role": "user",
            "content": question
        }

        st.session_state.conversation.append(user_message)

        show_message(user_message)

        with st.spinner("הסוכן בודק את נתוני המלאי... בעומס זה עשוי להימשך כדקה."):

            # Example questions stand alone, so they do not need the history.
            result = ask_agent(
                question,
                model=model,
                history=None if question == example_question else history
            )

        assistant_message = {
            "role": "assistant",
            "content": format_answer_hebrew(result),
            "result": result
        }

        st.session_state.conversation.append(
            assistant_message
        )

        show_message(assistant_message)

    from pathlib import Path
    from tempfile import TemporaryDirectory

    if "purchase_directory" not in st.session_state:
        st.session_state.purchase_directory = TemporaryDirectory()

    purchase_path = (
        Path(st.session_state.purchase_directory.name)
        / "purchase_requests.csv"
    )

    for index, message in enumerate(st.session_state.conversation):

        result = message.get("result")

        if not result or result["status"] != "ok":
            continue

        pending = message.setdefault(
            "pending_drafts",
            [draft.copy() for draft in result["pending_requests"]]
        )

        if not pending:
            continue

        st.warning("טיוטת רכש ממתינה לאישור שלך")

        st.dataframe([{"סטטוס": "ממתינה לאישור", "נדרש אישור": "כן", "מק״ט": draft["sku"], "כמות": draft["qty"], "סיבת הרכש": draft["reason"]} for draft in pending], hide_index=True)

        col1, col2 = st.columns(2)

        if col1.button(
            "אשר ושמור טיוטה",
            key=f"approve_{index}"
        ):

            while pending:

                draft = pending[0]

                try:
                    saved = agent.draft_purchase_request(
                        sku=draft["sku"],
                        qty=draft["qty"],
                        reason=draft["reason"],
                        approved=True,
                        output_path=purchase_path
                    )
                except Exception:
                    st.error("שמירת הטיוטה נכשלה.")
                    break

                if saved.get("status") == "Draft":
                    pending.pop(0)
                else:
                    st.error("שמירת הטיוטה נכשלה.")
                    break

            if not pending:
                st.session_state.conversation.append({
                    "role": "assistant",
                    "content": "טיוטת הרכש נשמרה לאחר אישורך."
                })

                st.rerun()

        if col2.button(
            "ביטול טיוטה",
            key=f"cancel_{index}"
        ):
            pending.clear()
            st.rerun()

    if purchase_path.exists():

        st.download_button(
            "הורדת טיוטות הרכש",
            data=purchase_path.read_text(encoding="utf-8-sig").encode("utf-8-sig"),
            file_name="purchase_requests.csv",
            mime="text/csv",
            key="chat_purchase_download"
        )
