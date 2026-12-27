# Chicago Food Safety Risk Dashboard

An interactive Streamlit dashboard that explores and ranks Chicago restaurant inspection records using precomputed estimates of next-inspection failure risk.

Developed during a one-month AI/ML internship at **TrackGenesis**, this project explores how historical inspection patterns and violation text can support inspection prioritisation.

## Project highlights

- Data cleaning, exploratory analysis, and historical feature engineering.
- Experiments with Random Forest, XGBoost, TF-IDF + Logistic Regression, and structured-data/text blend models.
- LLM-assisted scoring of written violation descriptions as an additional signal.
- A Streamlit dashboard for risk exploration, maps, ranked queues, restaurant histories, violation analytics, and model insights.

## Evaluation

The checked-in `model_metrics_all.csv` reports the following held-out test results for the **XGBoost + text blend (80/20)** model:

| Metric | Result |
|---|---:|
| Test PR-AUC / Average Precision | 0.3510 |
| Test failure prevalence | 24.32% |
| Failure rate among top 5% ranked | 44.73% |
| Lift in the top 5% | 1.84× |

PR-AUC is useful here because the target is imbalanced. The top-5% failure rate and lift show how concentrated observed failures are among the highest-ranked records.

The champion model was selected using inner calibration-period PR-AUC, not the outer test set. The figures above are retrospective test results, not guarantees of future outcomes.

### Important model distinction

The headline metrics above belong to the **XGBoost + text blend (80/20)** model. The current Streamlit dashboard's model selector exposes **standalone Random Forest and standalone XGBoost** predictions. The dashboard does not run the blended model or retrain any model at runtime. Its model selector changes which precomputed standalone probability column is used for ranking and visualisation.

## Dashboard

The app includes:
- Citywide overview and risk distribution
- Geographic risk map
- Ranked inspector queue
- Restaurant-level report card
- What-if exploration
- Violation analytics
- Seasonality and geography views
- Model metrics, calibration, and feature-importance views

## Run locally

Python 3.9 or later is recommended.

```bash
cd 03_working_app
pip install -r requirements.txt
streamlit run app.py
```

The dashboard reads supporting files from `02_my_model_artifacts/data/`. If `demo_data/restaurant_inspection_priority_list_sample.csv` exists, the app loads that smaller sample for demonstration and clearly labels the app as being in demo mode. Remove or rename the sample file locally to load the full priority list instead.

## Data sources and attribution

The inspection data originates from the **City of Chicago Data Portal — Food Inspections** dataset (dataset identifier `4ijn-s7e5`):

https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5

The repository contains derived data and model outputs used by this project. Consult the City of Chicago dataset's current terms and attribution requirements before reusing or redistributing source data.

## Repository structure

```
.
├── 02_my_model_artifacts/
│   ├── data/                 # Derived data, metrics and predictions
│   ├── models/               # Model artifacts
│   ├── model_manifest.json
│   └── METHODS_AND_METRICS.txt
├── 03_working_app/
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
└── demo_data/
    └── restaurant_inspection_priority_list_sample.csv
```

## My contribution

My work focused on the machine-learning workflow: data cleaning and exploration, historical feature engineering, model experimentation and evaluation, and incorporating violation-description signals into the risk-ranking approach. I also worked on translating model outputs into an interface for practical inspection-prioritisation exploration.

## Reproducibility and limitations

- The dashboard uses precomputed probabilities; it does not perform live inference.
- The complete preprocessing and training pipeline, including all encoded training features, is not bundled in this repository. The results and dashboard outputs can be inspected, but end-to-end model retraining is not currently reproducible from this repository alone.
- The dashboard's smaller demo sample is intended for interface preview only; its counts and distributions are not representative of the full dataset.
- Risk scores are estimates, not official regulatory classifications. Historical patterns may not generalise, and model performance can drift.
- The tool should not replace inspector judgement or official inspection procedures.
