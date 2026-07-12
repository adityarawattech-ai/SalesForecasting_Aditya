# Superstore Sales Analytics & Forecasting

![Dashboard Placeholder](docs/dashboard.png)

## Project Overview
This project presents an end-to-end data science and forecasting pipeline for the Superstore dataset. It encompasses exploratory data analysis, time-series statistical modeling (SARIMA), machine learning (XGBoost, Prophet), anomaly detection (Isolation Forest, Z-Score), and clustering (K-Means, PCA) to derive actionable supply chain and marketing strategies.

The project consists of two main components:
1. **Jupyter Notebook (`analysis.ipynb`)**: A comprehensive, publication-ready data science report detailing the methodology, mathematical justifications, and model evaluations.
2. **Streamlit App (`app.py`)**: An interactive web dashboard allowing stakeholders to explore historical data, dynamically generate forecasts, view detected anomalies, and analyze demand segments.

## Folder Structure
```text
├── analysis.ipynb         # Main data science notebook
├── app.py                 # Streamlit dashboard application
├── train.csv              # Raw transaction dataset
├── requirements.txt       # Project dependencies
├── generate_report.py     # Script to generate Word summary
├── summary.docx           # Executive summary report
├── README.md              # Project documentation
├── models/                # Serialized model artifacts (.pkl)
└── charts/                # Generated visualizations from notebook
```

## Installation

1. **Clone the repository** (if applicable) or navigate to the project directory.
2. **Create a virtual environment** (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Notebook
The Jupyter Notebook contains the full analytical pipeline from EDA to Machine Learning.
```bash
jupyter notebook analysis.ipynb
```
*Note: The notebook is configured to run end-to-end. Ensure `train.csv` is in the same directory.*

## Running the Streamlit Dashboard
The Streamlit app provides an interactive UI for business stakeholders.
```bash
streamlit run app.py
```
This will launch a local web server (usually at `http://localhost:8501`).

### Dashboard Pages:
- **Sales Dashboard**: Filter and explore historical revenue and order data.
- **Forecast Explorer**: Dynamically forecast sales horizons using Facebook Prophet.
- **Anomaly Report**: Identify historical supply chain disruptions or sales spikes using Isolation Forests.
- **Demand Segments**: Explore PCA visualizations of K-Means sub-category clusters to inform JIT inventory strategies.

## Deployment Steps
To deploy this application to Streamlit Community Cloud:
1. Push this repository to GitHub.
2. Log in to [share.streamlit.io](https://share.streamlit.io).
3. Click "New app" and point it to your GitHub repository and the `app.py` file.
4. Streamlit will automatically install the packages listed in `requirements.txt` and host the application.
