import os
from typing import Dict, List, Tuple

import pandas as pd
import plotly.express as px
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def load_data(uploaded_file) -> pd.DataFrame:
    """Load uploaded CSV into a DataFrame."""
    return pd.read_csv(uploaded_file)


def detect_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """Return numeric, categorical, and date-like columns."""
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    date_cols: List[str] = []
    for col in df.columns:
        if col in numeric_cols:
            continue
        if "date" in col.lower() or "time" in col.lower():
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() > 0:
                date_cols.append(col)

    return numeric_cols, categorical_cols, date_cols


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in a type-safe way."""
    cleaned_df = df.copy()

    numeric_cols = cleaned_df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())

    non_numeric_cols = cleaned_df.columns.difference(numeric_cols)
    for col in non_numeric_cols:
        mode = cleaned_df[col].mode(dropna=True)
        fallback = mode.iloc[0] if not mode.empty else "Unknown"
        cleaned_df[col] = cleaned_df[col].fillna(fallback)

    return cleaned_df


def calculate_kpis(df: pd.DataFrame, numeric_col: str) -> Dict[str, float]:
    """Compute base KPIs for the chosen numeric column."""
    if numeric_col not in df.columns:
        raise ValueError("Selected numeric column is not in the dataset.")
    if not pd.api.types.is_numeric_dtype(df[numeric_col]):
        raise ValueError("Selected column must be numeric.")

    return {
        "total_rows": int(len(df)),
        "mean_value": float(df[numeric_col].mean()),
        "sum_value": float(df[numeric_col].sum()),
    }


def create_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    chart_type: str,
):
    """Create Plotly chart with clean defaults."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError("Selected columns are not available in the dataset.")
    if not pd.api.types.is_numeric_dtype(df[y_col]):
        raise ValueError("Y-axis column must be numeric.")

    plot_df = df.copy()

    if chart_type == "Bar":
        fig = px.bar(plot_df, x=x_col, y=y_col, template="plotly_white")
    elif chart_type == "Line":
        if "date" in x_col.lower() or "time" in x_col.lower():
            plot_df[x_col] = pd.to_datetime(plot_df[x_col], errors="coerce")
            plot_df = plot_df.dropna(subset=[x_col])
            plot_df = plot_df.sort_values(by=x_col)
        fig = px.line(plot_df, x=x_col, y=y_col, markers=True, template="plotly_white")
    else:
        raise ValueError("Chart type must be either 'Bar' or 'Line'.")

    fig.update_layout(
        title=f"{chart_type} Chart: {y_col} by {x_col}",
        xaxis_title=x_col,
        yaxis_title=y_col,
        margin=dict(l=30, r=30, t=60, b=30),
    )
    return fig


def build_dataset_context(df: pd.DataFrame) -> str:
    """Build dataset context text for LLM prompt."""
    summary_stats = df.describe(include="all").fillna("").to_string()
    columns = ", ".join(df.columns.tolist())

    context = (
        "Dataset column names:\n"
        f"{columns}\n\n"
        "Dataset summary statistics:\n"
        f"{summary_stats}\n"
    )
    return context


def get_openai_client() -> OpenAI:
    """Initialize and return OpenAI client from environment configuration."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file.")
    return OpenAI(api_key=api_key)


def generate_insight(
    df: pd.DataFrame,
    user_question: str,
    model: str = "gpt-4o-mini",
) -> str:
    """Call OpenAI to produce business-focused insights."""
    if df is None or df.empty:
        raise ValueError("Dataframe is empty. Upload a valid dataset before requesting insights.")
    if not user_question.strip():
        raise ValueError("Please enter a business question.")

    client = get_openai_client()
    dataset_context = build_dataset_context(df)

    system_prompt = (
        "You are a business analyst. Provide concise, practical insights only from provided dataset context. "
        "Do NOT perform calculations, do NOT fabricate numbers, and do NOT infer unsupported facts."
    )
    user_prompt = (
        f"{dataset_context}\n"
        f"Business question:\n{user_question}\n\n"
        "Return output with exactly these section headers:\n"
        "Key Insights\n"
        "Trends\n"
        "Recommendations\n\n"
        "Keep it concise and business-focused."
    )

    try:
        response = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
    except Exception as exc:
        raise RuntimeError(f"OpenAI API error: {exc}") from exc

    return response.output_text.strip()
