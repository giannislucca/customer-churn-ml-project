# Customer Churn Prediction | Telco

End-to-end machine learning project for customer retention. A scikit-learn pipeline estimates churn risk using subscription, billing and service information, with a FastAPI REST endpoint and a Streamlit dashboard for batch predictions.

## Approach and evaluation

- Exploratory data analysis of 7,043 telecom records, including missing charges, tenure, contract and payment method.
- Stratified train/test split, numerical standardization and one-hot encoding.
- Class-weighted logistic regression and Random Forest comparison.

| Model | Test ROC-AUC | Recall (churn) | F1 (churn) |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.835 | 0.80 | 0.61 |
| Random Forest | 0.813 | 0.48 | 0.53 |

The original results are recorded in the EDA notebook. Logistic regression was selected because it identified substantially more customers who churned. The recovered training code reproduces the original logistic regression metrics. Its class-weighted probability is a risk score and has not been separately calibrated.

![ROC curve and confusion matrix](figures/test_evaluation.png)

## Quick start

Python 3.12. Create and activate a virtual environment, then install dependencies.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download [IBM's Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) and save it as `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

```bash
python -m src.train_model
python -m uvicorn src.api.app:app
```

Open [interactive Swagger documentation](http://127.0.0.1:8000/docs). In a second terminal, with the environment active:

```bash
python -m src.client_example data/clients_examples/client_1.json
```

The API returns `churn_probability`, `churn_prediction` and `risk_label`.

Run the batch dashboard:

```bash
streamlit run dashboard/churn_dashboard.py
```

Upload `data/clients_examples/sample_clients.csv` to inspect the predictions and risk distribution.

## Project structure

- `notebooks/` — original EDA, feature experiments and model comparison.
- `src/data_preparation.py` — cleaning and stratified split.
- `src/train_model.py` — training, evaluation and model serialization.
- `src/prediction_service.py` — shared validation and prediction logic.
- `src/api/app.py` — REST API.
- `dashboard/` — Streamlit batch interface.
- `data/clients_examples/` — example requests.

The training CSV and generated model are excluded from version control. Regenerate the model using the training command.

**Author:** Gian Lucca Sanza

