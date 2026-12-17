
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

page = st.sidebar.radio(
    "תפריט ניווט",
    ["צ׳אט עם הסוכן", "דשבורד מלאי"]
)

model = st.sidebar.selectbox(
    "בחירת מודל שפה",
    ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
)

if "conversation" not in st.session_state:
    st.session_state.conversation = []

if st.sidebar.button("שיחה חדשה"):
    st.session_state.conversation = []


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
        "מה מצב המלאי של SKU-015?",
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

        with st.spinner("הסוכן בודק את נתוני המלאי..."):

            result = agent.run_agent(
                question,
                model=model,
                history=history
            )

        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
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

        st.dataframe(pending, hide_index=True)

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
            data=purchase_path.read_bytes(),
            file_name="purchase_requests.csv",
            mime="text/csv",
            key="chat_purchase_download"
        )
