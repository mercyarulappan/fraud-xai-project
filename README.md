# Hybrid Explainable AI for Financial Fraud Detection

A Python project that detects potentially fraudulent financial transactions using a hybrid stacking ensemble and explains predictions with SHAP, LIME, or an occlusion-based fallback.

The project includes:

- Synthetic transaction-data generation
- Data cleaning, feature engineering, encoding and scaling
- SMOTE-based class balancing
- Logistic Regression, Random Forest and gradient-boosting base models
- A stacking meta-model
- Tuned fraud and suspicious-risk thresholds
- Local and global explainability
- A Flask dashboard and JSON prediction API
- Evaluation plots and metrics

## Project structure

```text
fraud_xai/
├── app.py                 # Flask dashboard and prediction API
├── train.py               # Training, evaluation and artifact generation
├── explain_report.py      # Generate explanation reports and comparisons
├── requirements.txt       # Python dependencies
├── src/
│   ├── data.py            # Synthetic transaction generator
│   ├── preprocess.py      # Cleaning and feature engineering
│   ├── resample.py        # SMOTE handling
│   ├── models.py          # Base model factories
│   ├── hybrid.py          # Stacking ensemble
│   ├── explain.py         # SHAP, LIME and occlusion explanations
│   ├── predict.py         # Transaction scoring and verdict generation
│   └── plots.py           # Evaluation plots
├── templates/
│   └── index.html         # Dashboard UI
├── data/                  # Generated transaction data
├── artifacts/             # Generated model bundle and test data
└── reports/               # Generated evaluation and explanation outputs
```

## Requirements

- Python 3.10 or newer
- Internet access for installing Python packages
- A terminal such as PowerShell

## Installation

Open PowerShell and move to the project directory:

```powershell
cd "C:\Users\A.MERCY\Downloads\fraud_xai_project (2)\fraud_xai"
```

Create a virtual environment:

```powershell
py -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `python` or `pip` uses an invalid Windows launcher, use the virtual environment executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train the model

Train using the bundled synthetic-data generator:

```powershell
python train.py
```

For a smaller, faster training run:

```powershell
python train.py --fast
```

To train with a custom CSV:

```powershell
python train.py --data "path\to\dataset.csv" --target is_fraud
```

The target column must contain binary labels. The bundled dashboard schema expects transaction fields used by `src/data.py`. For a different schema, update `FIELDS`/`DEFAULT` in `app.py` and the form in `templates/index.html`.

Training:

1. Splits data before preprocessing and resampling.
2. Fits preprocessing using training data only.
3. Evaluates a no-balancing, class-weighting and SMOTE Random Forest ablation.
4. Trains logistic regression, random forest and gradient-boosting base models.
5. Generates out-of-fold probabilities for the stacking meta-model.
6. Tunes the fraud threshold using training out-of-fold predictions.
7. Evaluates the models on an untouched test split.
8. Saves the fitted model bundle and reports.

Generated artifacts include:

- `artifacts/bundle.joblib`
- `artifacts/meta.json`
- `artifacts/test_raw.csv`
- `reports/results.csv`
- `reports/imbalance_ablation.csv`
- ROC, precision-recall, confusion-matrix and model-comparison plots

## Run the dashboard

After training:

```powershell
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

The dashboard accepts transaction values, loads held-out fraud or legitimate examples, and displays the risk score, verdict and explanation.

## Use the prediction API

Send a JSON request to `/api/predict`:

```powershell
$body = @{
    amount = 900
    hour = 2
    merchant_category = "jewelry"
    channel = "online"
    distance_from_home_km = 35
    txn_count_24h = 8
    avg_spend_30d = 60
    account_age_days = 900
    is_foreign = 1
    device_change = 1
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:5000/api/predict" `
  -ContentType "application/json" `
  -Body $body
```

The response contains the probability, three-way verdict, threshold information and feature contributions.

## Generate explainability reports

After training:

```powershell
python explain_report.py
```

This generates global feature-importance output, local explanation plots and SHAP-versus-LIME comparison reports in `reports/`.

## Model interpretation

The hybrid model combines the probabilities produced by multiple base learners using a logistic-regression meta-model.

The dashboard's verdict bands are:

- **Legitimate** — below the suspicious threshold
- **Suspicious** — between suspicious and fraud thresholds
- **Fraudulent** — at or above the fraud threshold

The tuned threshold is stored in `artifacts/meta.json` and the model bundle.

SHAP is used for the tree base learner where available. LIME explains the complete hybrid model. Occlusion removes or resets individual features and is also available as a dependency-free fallback.

## Reproducibility notes

- The train/test split uses a fixed random state.
- Preprocessing and SMOTE are fitted/applied without using test-set information.
- Cross-validation applies SMOTE only inside each training fold.
- The fraud threshold is tuned using training out-of-fold probabilities.
- Evaluation and dashboard scoring use the held-out test set or saved model bundle.

## Troubleshooting

### `ModuleNotFoundError: No module named '_loss'`

This can occur when loading a model bundle created with a different scikit-learn or Python environment.

Recreate the bundle using the current virtual environment:

```powershell
python train.py --fast
python app.py
```

Do not reuse the old `artifacts/bundle.joblib` if it was serialized under an incompatible environment.

### `pip.exe` cannot launch

Avoid the broken global `pip.exe` launcher and invoke pip through Python:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### `app.py` cannot find the bundle

Run `python train.py` first. The Flask app loads `artifacts/bundle.joblib` at startup.

## License

Add your preferred license before publishing the repository. For example, add an `LICENSE` file containing the MIT License and reference it here.

## Contributing

1. Fork the repository.
2. Create a feature branch.
3. Make and test your changes.
4. Submit a pull request with a clear description.
