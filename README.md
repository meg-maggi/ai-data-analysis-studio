# AI Data Analysis Studio

A beginner-friendly data analytics web application built using **Python, Pandas, NumPy, Streamlit, Plotly and Scikit-learn**.

Upload CSV or Excel datasets, explore data, perform cleaning, visualize patterns, detect unusual records and ask questions about your data.

## Features

- **Dataset Upload:** Upload CSV and Excel files (`.csv`, `.xlsx`, `.xls`).
- **Dataset Overview:** View dataset dimensions, column names, data types, missing values and duplicate rows.
- **Data Cleaning:** Remove duplicate records, trim extra spaces and fill missing values using median or mode.
- **Exploratory Data Analysis:** Generate descriptive statistics and explore data through interactive charts.
- **Data Visualization:** Create bar charts, line charts, scatter plots, histograms and box plots.
- **Correlation Analysis:** Explore relationships between numeric columns using a correlation heatmap.
- **Ask Your Data:** Ask natural-language questions using an optional local AI model through Ollama.
- **Anomaly Detection:** Identify potentially unusual records using the Isolation Forest algorithm.
- **Download Results:** Export cleaned datasets and anomaly detection results as CSV files.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Streamlit | Web application interface |
| Plotly | Interactive visualizations |
| Scikit-learn | Anomaly detection |
| Ollama | Optional local AI integration |

## Requirements

- Python 3.10 or newer
- pip
- Ollama and a compatible local model (optional, for AI-powered questions)

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd ai_data_analysis_project
```

### 3. Create a virtual environment

**Windows:**

```powershell
py -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Upload a CSV or Excel dataset and start exploring!

## Optional Local AI Setup

The application uses Ollama for AI-powered natural-language questions.

1. Download Ollama from https://ollama.com/download.
2. Install and start Ollama.
3. Download a compatible local model.
4. Make sure its model name matches the `OLLAMA_MODEL` setting in `analysis_utils.py`.
5. Restart the Streamlit application.

Ollama runs local models on your computer. No OpenAI API key is required.

**Note:** The other data analysis features work without Ollama. The natural-language AI question feature requires Ollama to be running with the configured model installed.

## Suggested Test Dataset

You can test the application using datasets containing numeric and categorical columns.

For example, a sales dataset could contain:

```text
OrderDate, Product, Category, Quantity, UnitPrice, Region
```

You can also use the Titanic dataset or other publicly available datasets from Kaggle.

## Project Structure

```text
ai_data_analysis_project/
│
├── app.py
├── analysis_utils.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
└── venv/
```

The virtual environment folder should not be uploaded to GitHub.

## Important Notes

- The application runs locally using Streamlit.
- Uploaded datasets are processed by the running application.
- Ollama is optional and is used for natural-language question answering.
- AI-generated explanations should be verified against actual data.
- Anomaly detection identifies potentially unusual records; it does not prove that a record is incorrect.

## Resume Description

**AI Data Analysis Studio | Python, Pandas, NumPy, Streamlit, Plotly, Scikit-learn, Ollama**

Developed an interactive data analysis application that supports CSV and Excel uploads, data cleaning, exploratory data analysis, interactive visualizations and anomaly detection using Isolation Forest. Designed a hybrid AI and Python architecture for natural-language dataset queries and result explanations using a local AI model.