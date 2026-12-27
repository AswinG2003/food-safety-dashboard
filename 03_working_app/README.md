# Streamlit Dashboard

The Streamlit application provides an interactive view of precomputed restaurant inspection risk estimates.

## Run

From this directory:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects supporting files in `../02_my_model_artifacts/data/`. When the repository-level `../demo_data/restaurant_inspection_priority_list_sample.csv` file exists, it is loaded instead of the full priority list and the sidebar displays a demo-mode warning. Delete or move that sample file locally to load the full priority list.

## Dashboard sections

| Tab | Description |
|---|---|
| Overview | Risk distribution and summary metrics |
| Risk Map | Geographic view of ranked records |
| Inspector Queue | Ranked restaurants and filters |
| Restaurant Report Card | Restaurant-level inspection history |
| What-If Simulator | Explore selected risk factors |
| Violation Analytics | Violation patterns |
| Seasonality & Geography | Temporal and geographic views |
| Model Insights | Metrics, calibration and feature importance |

## Model scope

The selector switches between precomputed **standalone Random Forest and XGBoost** probabilities. The dashboard does not retrain models or run live inference. The separate headline test metrics documented in the repository root README refer to the **XGBoost + text blend (80/20)** model, not either standalone selector option.
