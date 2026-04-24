import streamlit as st

from utils import (
    calculate_kpis,
    create_chart,
    detect_column_types,
    generate_insight,
    handle_missing_values,
    load_data,
)

st.set_page_config(page_title="AI-Powered Decision Intelligence Platform", layout="wide")
st.title("AI-Powered Decision Intelligence Platform")
st.caption("Upload data, visualize trends, and generate AI-driven business insights.")

st.markdown("## Upload")
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file to begin analysis.")
    st.stop()

try:
    raw_df = load_data(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the uploaded file: {exc}")
    st.stop()

if raw_df.empty:
    st.warning("The uploaded CSV is empty. Please upload a valid dataset.")
    st.stop()

df = handle_missing_values(raw_df)
numeric_cols, categorical_cols, date_cols = detect_column_types(df)

st.success("Dataset loaded successfully.")

col_left, col_right = st.columns([2, 1])
with col_left:
    st.subheader("Preview (First 10 Rows)")
    st.dataframe(df.head(10), use_container_width=True)

with col_right:
    st.subheader("Columns & Data Types")
    st.dataframe(
        df.dtypes.reset_index().rename(columns={"index": "Column", 0: "Data Type"}),
        use_container_width=True,
        hide_index=True,
    )

st.markdown("## KPIs")
if not numeric_cols:
    st.warning("No numeric columns found. KPIs and chart Y-axis need numeric data.")
else:
    kpi_col = st.selectbox("Select numeric column for KPI calculations", options=numeric_cols)
    try:
        kpis = calculate_kpis(df, kpi_col)
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Rows", f"{kpis['total_rows']:,}")
        k2.metric(f"Mean of {kpi_col}", f"{kpis['mean_value']:,.2f}")
        k3.metric(f"Sum of {kpi_col}", f"{kpis['sum_value']:,.2f}")
    except Exception as exc:
        st.error(f"Could not compute KPIs: {exc}")

st.markdown("## Visualization")
if not numeric_cols:
    st.info("Upload data with at least one numeric column to create charts.")
else:
    x_options = list(dict.fromkeys(categorical_cols + date_cols + numeric_cols))
    default_x = x_options[0] if x_options else None
    x_col = st.selectbox("Select X-axis", options=x_options, index=0 if default_x else None)
    y_col = st.selectbox("Select Y-axis (numeric)", options=numeric_cols)
    chart_type = st.radio("Chart Type", options=["Bar", "Line"], horizontal=True)

    if not x_col or not y_col:
        st.warning("Please select valid X and Y columns.")
    else:
        try:
            chart = create_chart(df, x_col=x_col, y_col=y_col, chart_type=chart_type)
            st.plotly_chart(chart, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not generate chart: {exc}")

st.markdown("## AI Insights")
question = st.text_area(
    "Ask a business question about this dataset",
    placeholder="Example: Which customer segment should we prioritize for growth?",
)

if st.button("Generate Insight", type="primary"):
    if not question.strip():
        st.warning("Please enter a business question before generating insights.")
    else:
        with st.spinner("Generating business insights..."):
            try:
                insight = generate_insight(df=df, user_question=question)
                st.markdown("### Insight")
                st.write(insight)
            except Exception as exc:
                st.error(f"Could not generate AI insights: {exc}")
