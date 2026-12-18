
import streamlit as st
import pandas as pd
import plotly.express as px

from analysis_utils import (
    profile_data,
    clean_data,
    generate_insights,
    detect_anomalies,
    answer_question
)


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Data Analysis Studio",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# 2. CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main-header {
        font-size: 2.25rem;
        font-weight: 800;
        letter-spacing: -1px;
    }

    .sub-header {
        color: #64748b;
        margin-top: -12px;
    }

    div[data-testid="stMetric"] {
        background: #f8fafc;
        padding: 14px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }

    .small-note {
        color: #64748b;
        font-size: 0.88rem;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-header">📊 AI Data Analysis Studio</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">'
    'Upload a dataset, explore patterns, discover insights '
    'and ask questions in plain English.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    uploaded = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx", "xls"]
    )

    st.caption(
        "Your file is processed in this app session."
    )

    st.divider()

    st.markdown("**Local AI Assistant**")

    st.caption(
        "Uses Ollama to answer questions with a local AI model. "
        "No paid API key is required."
    )


# --------------------------------------------------
# 5. UPLOAD SCREEN
# --------------------------------------------------

if uploaded is None:

    st.info(
        "👈 Upload a CSV or Excel file from the sidebar to get started."
    )

    st.subheader("What you can do")

    c1, c2, c3 = st.columns(3)

    c1.markdown("""
    ### 🧹 Clean data

    Review missing values, remove duplicates and prepare columns.
    """)

    c2.markdown("""
    ### 📈 Explore data

    View statistics, distributions, correlations and charts.
    """)

    c3.markdown("""
    ### 💬 Ask questions

    Ask questions about your dataset using natural language.
    """)

    st.stop()


# --------------------------------------------------
# 6. READ UPLOADED DATASET
# --------------------------------------------------

try:

    if uploaded.name.lower().endswith(".csv"):

        raw_df = pd.read_csv(uploaded)

    else:

        raw_df = pd.read_excel(uploaded)

except Exception as exc:

    st.error(f"Could not read this file: {exc}")
    st.stop()


if raw_df.empty:

    st.warning("The uploaded file has no rows.")
    st.stop()


st.success(
    f"Loaded **{uploaded.name}** — "
    f"{len(raw_df):,} rows × {len(raw_df.columns):,} columns"
)


with st.expander("Preview original data", expanded=False):

    st.dataframe(
        raw_df.head(20),
        use_container_width=True
    )


# --------------------------------------------------
# 7. APPLICATION TABS
# --------------------------------------------------

tab_overview, tab_clean, tab_explore, tab_ai, tab_anomaly = st.tabs(
    [
        "Overview",
        "Data Cleaning",
        "Explore & Visualize",
        "Ask Your Data",
        "Anomaly Detection"
    ]
)


# --------------------------------------------------
# 8. DATASET OVERVIEW
# --------------------------------------------------

with tab_overview:

    st.subheader("Dataset overview")

    profile = profile_data(raw_df)

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Rows",
        f"{profile['rows']:,}"
    )

    m2.metric(
        "Columns",
        f"{profile['columns']:,}"
    )

    m3.metric(
        "Duplicate rows",
        f"{profile['duplicates']:,}"
    )

    total_missing = sum(profile["missing_values"].values())

    m4.metric(
        "Missing cells",
        f"{total_missing:,}"
    )

    left, right = st.columns(2)

    with left:

        st.markdown("**Column information**")

        column_info = pd.DataFrame({
            "Column": profile["column_names"],
            "Data Type": [
                profile["data_types"][column]
                for column in profile["column_names"]
            ],
            "Non-null Values": [
                int(raw_df[column].notna().sum())
                for column in profile["column_names"]
            ],
            "Missing Values": [
                profile["missing_values"][column]
                for column in profile["column_names"]
            ]
        })

        st.dataframe(
            column_info,
            use_container_width=True,
            hide_index=True
        )

    with right:

        st.markdown("**Missing values by column**")

        missing = pd.DataFrame({
            "Column": list(profile["missing_values"].keys()),
            "Missing": list(profile["missing_values"].values())
        })

        missing = missing[missing["Missing"] > 0]

        if missing.empty:

            st.success("No missing values found.")

        else:

            fig = px.bar(
                missing,
                x="Column",
                y="Missing",
                title="Missing values"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown("**Quick insights**")

    for insight in generate_insights(raw_df):

        st.markdown(f"- {insight}")


# --------------------------------------------------
# 9. DATA CLEANING
# --------------------------------------------------

with tab_clean:

    st.subheader("Clean your dataset")

    st.write(
        "Choose cleaning operations, then apply them "
        "to create a cleaned copy."
    )

    drop_duplicates = st.checkbox(
        "Remove duplicate rows",
        value=True
    )

    fill_missing = st.selectbox(
        "Missing-value treatment",
        [
            "Keep as-is",
            "Fill numeric with median and text with mode"
        ]
    )

    st.caption(
        "Extra spaces in column names and text values "
        "are trimmed automatically."
    )

    if st.button("Apply cleaning", type="primary"):

        cleaned = clean_data(
            raw_df,
            remove_duplicates=drop_duplicates,
            fill_missing=(fill_missing != "Keep as-is")
        )

        st.session_state["cleaned_df"] = cleaned

        st.success(
            f"Cleaning complete: "
            f"{len(raw_df) - len(cleaned):,} rows removed."
        )

    active_df = st.session_state.get(
        "cleaned_df",
        raw_df
    )

    st.caption(
        f"Current working dataset: "
        f"{len(active_df):,} rows × "
        f"{len(active_df.columns):,} columns"
    )

    st.dataframe(
        active_df.head(30),
        use_container_width=True
    )

    st.download_button(
        "Download cleaned CSV",
        active_df.to_csv(index=False).encode("utf-8"),
        "cleaned_data.csv",
        "text/csv"
    )


# Use cleaned data in the remaining sections.

df = st.session_state.get(
    "cleaned_df",
    raw_df
)


# --------------------------------------------------
# 10. DATA EXPLORATION AND VISUALIZATION
# --------------------------------------------------

with tab_explore:

    st.subheader("Explore and visualize")

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    all_cols = df.columns.tolist()

    if not all_cols:

        st.warning("No columns are available.")

    else:

        col_a, col_b = st.columns(2)

        with col_a:

            x_col = st.selectbox(
                "X-axis / category",
                all_cols,
                key="chart_x"
            )

        with col_b:

            y_options = numeric_cols if numeric_cols else all_cols

            y_col = st.selectbox(
                "Y-axis / value",
                y_options,
                key="chart_y"
            )

        chart_type = st.selectbox(
            "Chart type",
            [
                "Bar",
                "Line",
                "Scatter",
                "Histogram",
                "Box"
            ]
        )

        if chart_type == "Histogram":

            if not pd.api.types.is_numeric_dtype(df[y_col]):

                st.warning(
                    "Histogram works best with a numeric column."
                )

            else:

                fig = px.histogram(
                    df,
                    x=y_col,
                    title=f"Distribution of {y_col}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        elif chart_type == "Box":

            if not pd.api.types.is_numeric_dtype(df[y_col]):

                st.warning(
                    "Box plots require a numeric value column."
                )

            else:

                fig = px.box(
                    df,
                    x=x_col if x_col != y_col else None,
                    y=y_col,
                    title=f"Distribution of {y_col}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        elif chart_type == "Scatter":

            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                title=f"{x_col} vs {y_col}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        elif chart_type == "Line":

            fig = px.line(
                df,
                x=x_col,
                y=y_col,
                title=f"{y_col} by {x_col}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            fig = px.bar(
                df,
                x=x_col,
                y=y_col,
                title=f"{y_col} by {x_col}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # Correlation matrix

    if len(numeric_cols) >= 2:

        st.markdown("**Correlation matrix**")

        corr = df[numeric_cols].corr(
            numeric_only=True
        )

        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            title="Numeric feature correlations"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Descriptive statistics

    st.markdown("**Descriptive statistics**")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )


# --------------------------------------------------
# 11. ASK YOUR DATA - LOCAL AI
# --------------------------------------------------

with tab_ai:

    st.subheader("Ask questions about your data")

    st.caption(
        "Ask questions in simple English. "
        "Ollama understands your question, Python calculates "
        "the result, and AI explains it."
    )

    question = st.text_input(
        "Your question",
        placeholder="e.g. Which category has the highest sales?"
    )

    if st.button(
        "Get answer",
        type="primary",
        disabled=not question.strip()
    ):

        with st.spinner("Analyzing your dataset..."):

            result = answer_question(
                df,
                question
            )

        st.markdown("### Answer")

        st.markdown(result)

    st.markdown("**Suggested questions**")

    suggestions = [
        "How many rows and columns are in this dataset?",
        "Which numeric column has the highest average?",
        "Which columns contain missing values?",
        "Give me three important insights from this dataset."
    ]

    for item in suggestions:

        if st.button(
            item,
            key=f"suggest_{item}"
        ):

            with st.spinner("Analyzing..."):

                result = answer_question(
                    df,
                    item
                )

            st.markdown("### Answer")

            st.markdown(result)


# --------------------------------------------------
# 12. ANOMALY DETECTION
# --------------------------------------------------

with tab_anomaly:

    st.subheader("Unusual-value detection")

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if len(numeric_cols) == 0:

        st.info(
            "Anomaly detection requires at least one numeric column."
        )

    elif len(df) < 5:

        st.info(
            "At least five rows are required for anomaly detection."
        )

    else:

        st.write(
            "The system uses Isolation Forest to identify "
            "potentially unusual rows in the numeric data."
        )

        if st.button(
            "Detect anomalies",
            type="primary"
        ):

            with st.spinner("Detecting unusual rows..."):

                result = detect_anomalies(df)

                st.session_state["anomaly_result"] = result

        if "anomaly_result" in st.session_state:

            result = st.session_state["anomaly_result"]

            if result.empty or "Anomaly" not in result.columns:

                st.warning(
                    "Anomaly detection could not be completed."
                )

            else:

                anomaly_count = int(
                    result["Anomaly"].sum()
                )

                st.metric(
                    "Potential unusual rows",
                    f"{anomaly_count:,}"
                )

                st.dataframe(
                    result,
                    width="stretch"
                )

                st.download_button(
                    "Download anomaly results",
                    result.to_csv(index=False).encode("utf-8"),
                    "anomaly_results.csv",
                    "text/csv"
                )


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    '<p class="small-note">'
    'AI Data Analysis Studio • Built with Python, '
    'Pandas, Streamlit, Plotly and Ollama'
    '</p>',
    unsafe_allow_html=True
)
