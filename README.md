# Chicago Food Safety Risk Dashboard

An interactive Streamlit dashboard that helps explore and prioritise Chicago restaurant inspections using estimated inspection-failure risk scores.

This project was developed during a one-month AI/ML internship at **TrackGenesis**. The goal was to turn historical inspection information into a ranked, interpretable decision-support view for inspection prioritisation.

## Project highlights

- Explores restaurant inspection records and risk patterns.
- Uses historical inspection information and engineered features such as prior failures, violation counts, and inspection intervals.
- Compares Random Forest, XGBoost, TF-IDF + Logistic Regression, and structured-data/text blend approaches.
- Converts violation text into an additional numerical signal using an LLM-assisted scoring approach.
- Provides an interactive Streamlit dashboard for risk exploration, restaurant rankings, geography, violation trends, and model insights.

## Held-out evaluation

The checked-in `model_metrics_all.csv` reports the following result for the **XGBoost + text blend (80/20)** model:

| Metric | Result |
|---|---:|
| Test PR-AUC / Average Precision | 0.3510 |
| Test failure prevalence | 24.32% |
| Failure rate among top 5% ranked | 44.73% |
| Lift in the top 5% | 1.84× |

PR-AUC is reported because the target is imbalanced. The ranking lift provides an operational view of how concentrated failures are among the highest-ranked restaurants.

These are retrospective test-set results, not a guarantee of future inspection outcomes. The risk scores are decision-support estimates, not official regulatory classifications.

## Dashboard

The Streamlit application includes:
- Citywide overview and risk distribution
- Geographic risk map
- Ranked inspector queue
- Restaurant-level history and report card
- What-if exploration
- Violation analytics
- Seasonality and geography views
- Model metrics, calibration, and feature-importance views

**Implementation note:** the current dashboard uses precomputed probabilities and metadata. The full preprocessing and live-inference pipeline is not bundled into the dashboard, so changing a dashboard model selector does not retrain or run a new prediction.

## Repository structure

```
.
├── 02_my_model_artifacts/
│   ├── data/                 # Evaluation outputs and dashboard data
│   ├── models/               # Model artifacts
│   └── METHODS_AND_METRICS.txt
└── 03_working_app/
    ├── app.py
    ├── requirements.txt
    └── README.md
```

## Run the dashboard locally

Python 3.9 or later is recommended.

From the repository root:

```bash
cd 03_working_app
pip install -r requirements.txt
streamlit run app.py
```

The dashboard expects its supporting data files under `02_my_model_artifacts/data/`, following the repository structure above.

## Tech stack

- **Language:** Python
- **Data processing:** pandas, NumPy
- **Machine learning:** scikit-learn, Random Forest, XGBoost
- **NLP:** TF-IDF, Logistic Regression, LLM-assisted text scoring
- **Dashboard:** Streamlit, Plotly, PyDeck

## My contribution

My work focused on the machine-learning workflow: data cleaning and exploration, historical feature engineering, model experimentation and evaluation, and incorporating violation-description signals into the risk-ranking approach. The project also provided experience translating model outputs into an interface that supports a practical prioritisation workflow.

## Responsible use

The model is an experimental decision-support project. Historical patterns may not generalise to current conditions, probabilities can drift, and the system should not replace inspector judgement or official inspection procedures.
