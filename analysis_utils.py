
import json
import os
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# 1. DATASET PROFILE
# --------------------------------------------------

def profile_data(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "numeric_columns": df.select_dtypes(
            include=np.number
        ).columns.tolist(),
        "categorical_columns": df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
    }


# --------------------------------------------------
# 2. DATA CLEANING
# --------------------------------------------------

def clean_data(
    df: pd.DataFrame,
    remove_duplicates=True,
    fill_missing=False
) -> pd.DataFrame:

    cleaned = df.copy()

    cleaned.columns = cleaned.columns.astype(str).str.strip()

    for column in cleaned.select_dtypes(include="object").columns:
        cleaned[column] = cleaned[column].str.strip()

    if remove_duplicates:
        cleaned = cleaned.drop_duplicates()

    if fill_missing:
        for column in cleaned.columns:

            if cleaned[column].isnull().any():

                if pd.api.types.is_numeric_dtype(cleaned[column]):
                    cleaned[column] = cleaned[column].fillna(
                        cleaned[column].median()
                    )

                else:
                    mode = cleaned[column].mode()

                    if not mode.empty:
                        cleaned[column] = cleaned[column].fillna(
                            mode.iloc[0]
                        )

    return cleaned


# --------------------------------------------------
# 3. AUTOMATIC DATASET INSIGHTS
# --------------------------------------------------

def generate_insights(df: pd.DataFrame) -> list:

    insights = []

    insights.append(
        f"The dataset contains {len(df)} rows and "
        f"{len(df.columns)} columns."
    )

    missing = int(df.isnull().sum().sum())

    insights.append(
        f"The dataset contains {missing} missing values."
    )

    duplicates = int(df.duplicated().sum())

    insights.append(
        f"The dataset contains {duplicates} duplicate rows."
    )

    numeric = df.select_dtypes(include=np.number)

    for column in numeric.columns:

        if numeric[column].notna().any():

            insights.append(
                f"{column}: average = {numeric[column].mean():.2f}, "
                f"minimum = {numeric[column].min():.2f}, "
                f"maximum = {numeric[column].max():.2f}."
            )

    return insights


# --------------------------------------------------
# 4. ANOMALY DETECTION
# --------------------------------------------------

def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:

    numeric = df.select_dtypes(include=np.number).copy()

    if numeric.empty or len(numeric) < 5:
        return pd.DataFrame()

    numeric = numeric.replace(
        [np.inf, -np.inf],
        np.nan
    )

    numeric = numeric.fillna(
        numeric.median()
    ).fillna(0)

    model = IsolationForest(
        contamination="auto",
        random_state=42
    )

    predictions = model.fit_predict(numeric)

    result = df.copy()
    result["Anomaly"] = predictions == -1

    return result


# --------------------------------------------------
# 5. DATASET CONTEXT FOR AI
# --------------------------------------------------

def get_dataset_context(df: pd.DataFrame) -> dict:

    context = profile_data(df)

    context["sample_data"] = (
        df.head(5).to_dict(orient="records")
    )

    context["numeric_summary"] = (
        df.describe().replace({np.nan: None}).to_dict()
    )

    return context


# --------------------------------------------------
# 6. OLLAMA CONFIGURATION
# --------------------------------------------------

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/chat"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:3b"
)


# --------------------------------------------------
# 7. CONNECT TO LOCAL OLLAMA
# --------------------------------------------------

def ask_ollama(messages, json_mode=False):

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False
    }

    if json_mode:
        payload["format"] = "json"

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=180
    ) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

    return result["message"]["content"]


# --------------------------------------------------
# 8. AI UNDERSTANDS THE QUESTION
# --------------------------------------------------

def understand_question(
    df: pd.DataFrame,
    question: str
) -> dict:

    context = get_dataset_context(df)

    prompt = f"""
You are an intelligent data analysis assistant.

Understand the user's question and convert it into a JSON plan.

DATASET INFORMATION:
{json.dumps(context, default=str)}

USER QUESTION:
{question}

AVAILABLE OPERATIONS:

1. dataset_summary
2. missing_values
3. duplicate_count
4. column_stats
5. value_counts
6. group_aggregate
7. correlation
8. top_rows
9. clarify

Return ONLY valid JSON.

Use this structure:

{{
    "operation": "operation_name",
    "column": "column_name",
    "group_column": "column_name",
    "aggregate": "mean",
    "limit": 5,
    "message": "clarification if needed"
}}

RULES:

- Use only actual column names.
- Never invent column names.
- Choose the operation that best matches the question.
- For group_aggregate, use a valid numeric column.
- For value_counts, select the requested category column.
- If the question is unclear, use clarify.
"""

    response = ask_ollama(
        [{"role": "user", "content": prompt}],
        json_mode=True
    )

    return json.loads(response)


# --------------------------------------------------
# 9. PYTHON EXECUTES THE ANALYSIS
# --------------------------------------------------

def execute_analysis(
    df: pd.DataFrame,
    plan: dict
):

    operation = plan.get("operation")

    column = plan.get("column")
    group_column = plan.get("group_column")

    if operation == "dataset_summary":

        return profile_data(df)

    elif operation == "missing_values":

        return df.isnull().sum().to_dict()

    elif operation == "duplicate_count":

        return int(df.duplicated().sum())

    elif operation == "column_stats":

        if column not in df.columns:
            return "The requested column does not exist."

        series = df[column]

        if pd.api.types.is_numeric_dtype(series):
            return series.describe().to_dict()

        return {
            "unique_values": int(series.nunique()),
            "most_common": series.mode().head(10).tolist()
        }

    elif operation == "value_counts":

        if column not in df.columns:
            return "The requested column does not exist."

        return df[column].value_counts(
            dropna=False
        ).to_dict()

    elif operation == "group_aggregate":

        aggregate = plan.get("aggregate", "mean")

        if (
            group_column not in df.columns
            or column not in df.columns
        ):
            return "One or more requested columns do not exist."

        if not pd.api.types.is_numeric_dtype(df[column]):
            return "The aggregation column must be numeric."

        allowed = [
            "mean", "sum", "min",
            "max", "count", "median"
        ]

        if aggregate not in allowed:
            return "Unsupported aggregation."

        result = df.groupby(
            group_column
        )[column].agg(aggregate)

        return result.to_dict()

    elif operation == "correlation":

        numeric = df.select_dtypes(include=np.number)

        if numeric.shape[1] < 2:
            return "At least two numeric columns are required."

        return numeric.corr().round(3).to_dict()

    elif operation == "top_rows":

        limit = plan.get("limit", 5)

        try:
            limit = max(1, min(int(limit), 20))
        except (ValueError, TypeError):
            limit = 5

        return df.head(limit).to_dict(orient="records")

    elif operation == "clarify":

        return plan.get(
            "message",
            "Could you rephrase your question?"
        )

    return "I could not identify the required analysis."


# --------------------------------------------------
# 10. OFFLINE FALLBACK
# --------------------------------------------------

def offline_answer(
    df: pd.DataFrame,
    question: str
) -> str:

    return (
        "The local AI model is currently unavailable.\n\n"
        "Your dataset is loaded successfully, and the "
        "Python analysis features are still available.\n\n"
        "Please start Ollama and ensure the selected "
        "local model is installed to use AI-powered questions."
    )


# --------------------------------------------------
# 11. HYBRID AI + PYTHON ANSWERING
# --------------------------------------------------

def answer_question(
    df: pd.DataFrame,
    question: str,
    api_key=None
) -> str:

    # api_key is retained for compatibility with app.py.
    # No paid API service is used.

    try:

        # Step 1: AI understands the question.
        plan = understand_question(df, question)

        # Step 2: Python performs accurate calculations.
        result = execute_analysis(df, plan)

        # Step 3: AI explains the calculated result.
        explanation_prompt = f"""
You are an intelligent data analysis assistant.

USER QUESTION:
{question}

ANALYSIS PERFORMED BY PYTHON:
{json.dumps(result, default=str)}

Explain the actual result clearly in simple English.

RULES:
- Use the supplied Python result.
- Do not invent numbers or facts.
- Give a direct answer first.
- Explain important findings briefly.
"""

        explanation = ask_ollama([
            {
                "role": "user",
                "content": explanation_prompt
            }
        ])

        return explanation

    except (
        urllib.error.URLError,
        TimeoutError,
        ConnectionError
    ):

        return offline_answer(df, question)

    except Exception as error:

        return (
            f"Analysis could not be completed: {error}"
        )


# --------------------------------------------------
# 12. CHART SUGGESTIONS
# --------------------------------------------------

def suggest_chart(df: pd.DataFrame) -> list:

    suggestions = []

    numeric = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if categorical:

        suggestions.append({
            "type": "bar",
            "x": categorical[0],
            "y": None,
            "title": f"Distribution of {categorical[0]}"
        })

    if numeric:

        suggestions.append({
            "type": "histogram",
            "x": numeric[0],
            "y": None,
            "title": f"Distribution of {numeric[0]}"
        })

    if len(numeric) >= 2:

        suggestions.append({
            "type": "scatter",
            "x": numeric[0],
            "y": numeric[1],
            "title": f"{numeric[0]} vs {numeric[1]}"
        })

    return suggestions
