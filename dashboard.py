
import streamlit as st
import agent

def render_dashboard():

    service_level = st.sidebar.selectbox(
        "רמת שירות לחישובי המלאי",
        [0.90, 0.95, 0.99],
        index=1,
        format_func=lambda x: f"{x:.0%}"
    )

    summary = agent.reorder_summary(
        service_level=service_level
    )

    recommended = summary[summary["needs_order"]].copy()

    st.header("סקירת מצב המלאי")

    col1, col2, col3 = st.columns(3)

    col1.metric("סה״כ פריטים", len(summary))
    col2.metric("פריטים להזמנה", len(recommended))
    col3.metric("רמת שירות", f"{service_level:.0%}")

    st.subheader("פריטים להזמנה היום")

    table = recommended[
        ["sku", "name", "inventory_position", 
         "ROP", "recommended_qty"]
    ].rename(columns={
        "sku": "מק״ט",
        "name": "פריט",
        "inventory_position": "מלאי כולל",
        "ROP": "נקודת הזמנה",
        "recommended_qty": "כמות מומלצת"
    })

    table["סיבה להזמנה"] = (
        "המלאי הגיע לנקודת ההזמנה או נמוך ממנה"
    )

    table.insert(0, "בחירה", False)

    edited_table = st.data_editor(
        table,
        hide_index=True,
        use_container_width=True,
        height=460,
        disabled=list(table.columns[1:]),
        key=f"orders_{service_level}",
        column_config={
            "בחירה": st.column_config.CheckboxColumn()
        }
    )

    selected = edited_table[edited_table["בחירה"]]

    st.info(f"נבחרו {len(selected)} פריטים להזמנה")

    from pathlib import Path
    from tempfile import TemporaryDirectory

    if "dashboard_pending" not in st.session_state:
        st.session_state.dashboard_pending = []

    if "purchase_directory" not in st.session_state:
        st.session_state.purchase_directory = TemporaryDirectory()

    purchase_path = (
        Path(st.session_state.purchase_directory.name)
        / "purchase_requests.csv"
    )

    if st.button(
        "הכנת טיוטות הזמנה",
        disabled=selected.empty or bool(st.session_state.dashboard_pending)
    ):
        pending = []

        for _, row in selected.iterrows():
            draft = agent.draft_purchase_request(
                sku=row["מק״ט"],
                qty=int(row["כמות מומלצת"]),
                reason=row["סיבה להזמנה"],
                approved=False
            )

            if draft.get("status") == "pending_approval":
                pending.append(draft)
            else:
                st.error("לא ניתן להכין את הטיוטה.")

        st.session_state.dashboard_pending = pending

    if st.session_state.dashboard_pending:

        st.warning("הטיוטות ממתינות לאישור שלך")

        st.dataframe(
            [{"סטטוס": "ממתינה לאישור", "נדרש אישור": "כן", "מק״ט": draft["sku"], "כמות": draft["qty"], "סיבת הרכש": draft["reason"]} for draft in st.session_state.dashboard_pending],
            hide_index=True,
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        if col1.button("אשר ושמור טיוטות"):

            while st.session_state.dashboard_pending:

                draft = st.session_state.dashboard_pending[0]

                try:
                    result = agent.draft_purchase_request(
                        sku=draft["sku"],
                        qty=draft["qty"],
                        reason=draft["reason"],
                        approved=True,
                        output_path=purchase_path
                    )
                except Exception:
                    st.error("שמירת הטיוטה נכשלה.")
                    break

                if result.get("status") == "Draft":
                    st.session_state.dashboard_pending.pop(0)
                else:
                    st.error("שמירת הטיוטה נכשלה.")
                    break

            if not st.session_state.dashboard_pending:
                st.success("טיוטות ההזמנה נשמרו בהצלחה!")

        if col2.button("ביטול"):
            st.session_state.dashboard_pending = []
            st.rerun()

    if purchase_path.exists():
        st.download_button(
            "הורדת טיוטות הזמנות הרכש",
            data=purchase_path.read_text(encoding="utf-8-sig").encode("utf-8-sig"),
            file_name="purchase_requests.csv",
            mime="text/csv"
        )

    import pandas as pd

    st.divider()
    st.header("ניתוח פריט")

    sku = st.selectbox(
        "בחרו פריט לניתוח",
        summary["sku"].tolist(),
        format_func=lambda x: (
            f"{x} - "
            + summary.loc[summary["sku"] == x, "name"].iloc[0]
        )
    )

    item = summary[summary["sku"] == sku].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric("מלאי כולל", int(item["inventory_position"]))
    col2.metric("נקודת הזמנה", int(item["ROP"]))
    col3.metric("מלאי ביטחון", float(item["SS"]))

    st.subheader("השוואת מלאי לנקודת ההזמנה")

    comparison = pd.DataFrame({
        "יחידות": [
            item["inventory_position"],
            item["ROP"]
        ]
    }, index=["מלאי כולל", "נקודת הזמנה"])

    st.bar_chart(comparison)

    st.subheader("היסטוריית ביקושים – 90 ימים אחרונים")

    end_date = agent.demand["date"].max()
    start_date = end_date - pd.Timedelta(days=89)

    history = agent.demand[
        (agent.demand["sku"] == sku) &
        (agent.demand["date"] >= start_date)
    ].sort_values("date")

    st.line_chart(history.set_index("date")["qty"])

    st.caption(f"ימי היסטוריה זמינים: {len(history)}")

    if "Insufficient demand history" in item["warnings"]:
        st.warning("אין מספיק היסטוריית ביקושים להערכה אמינה.")

    if "No historical demand" in item["warnings"]:
        st.warning("לא נמצא ביקוש היסטורי לפריט.")
