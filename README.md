# AI-Powered Decision Intelligence Platform

A professional Streamlit application that combines data analysis, interactive visualization, and AI-generated business insights from uploaded CSV files.

This project is designed to be portfolio-ready for Data Analyst and AI-focused roles by demonstrating practical use of Python, Pandas, Plotly, and OpenAI in a decision-support workflow.

## Features

- CSV file upload with instant dataset preview
- Automatic column type detection (numeric, categorical, and date-like)
- Missing value handling for robust downstream analysis
- KPI dashboard:
  - Total rows
  - Mean of selected numeric column
  - Sum of selected numeric column
- Interactive Plotly charts:
  - User-selected X-axis and Y-axis
  - Bar and line chart options
- AI Insight Generator powered by OpenAI:
  - Uses dataset summary and column metadata
  - Answers business questions in plain language
  - Avoids using the LLM for numeric calculations
- Clean and modular code structure (`app.py` + `utils.py`)
- Environment-based API key management via `.env`

## Tech Stack

- Python
- Streamlit
- Pandas
- Plotly
- OpenAI API
- python-dotenv

## Project Structure

```text
.
├── app.py
├── utils.py
├── requirements.txt
├── .env.example
└── README.md
```

## Setup Instructions

1. Clone the repository:

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure environment variables:

- Copy `.env.example` to `.env`
- Add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

5. Run the Streamlit app:

```bash
streamlit run app.py
```

## Sample Use Case

1. Upload a sales or customer dataset (`.csv`).
2. Review first 10 rows and check column data types.
3. Select a revenue-related numeric column to view KPIs.
4. Build a chart (for example, `Region` vs `Revenue`) to spot trends.
5. Ask:
   - "Which segment appears to drive the highest business value?"
   - "What trend should leadership focus on next quarter?"
6. Use the generated AI insight as a starting point for strategic discussion.

## Notes

- The app is dataset-agnostic and avoids hardcoded assumptions.
- LLM output is used only for interpretation and recommendations, not raw math.
- For production use, consider adding authentication, rate limiting, and logging.
