# SberAuto session conversion predictor

This project predicts whether a visitor will take a lead-related action during a SberAuto website session. Examples include clicking a phone number, opening a chat, and submitting a callback request. A positive prediction can represent a click alone. It does not imply a completed purchase. Write to ermike2018@gmail.com to get datasets.

The project includes an [exploratory analysis notebook](sberauto_ml_service/eda_for_ml.ipynb), a scikit-learn training pipeline, a command-line predictor, and a FastAPI service for single and batch predictions.

## Run a prediction

The saved model and [sample visit](sberauto_ml_service/sberauto_ml_service/sample_input.json) are enough to run inference. The raw analytics files are only needed for training.

Start at the repository root in PowerShell. These commands create a virtual environment and install the scikit-learn version recorded in the saved model.

```powershell
cd sberauto_ml_service/sberauto_ml_service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt "scikit-learn==1.9.0"
python -m src.predict --json sample_input.json
```

On macOS or Linux, use `source .venv/bin/activate` for the activation step. Run all remaining commands from the directory containing `requirements.txt`.

The CLI reads a single visit as a JSON object and returns three fields.

| Field         | Type    | Meaning                              |
| ------------- | ------- | ------------------------------------ |
| `probability` | Float   | Model score for a target action      |
| `threshold`   | Float   | Decision cutoff (about 0.77)         |
| `prediction`  | Integer | `1` if score ≥ cutoff, `0` otherwise |

The classifier uses balanced class weights. Treat the score as a ranking signal until you validate its calibration on representative traffic.

## Serve predictions with FastAPI

```powershell
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to explore the request schemas. To try the endpoints from a second PowerShell terminal, open it in the directory containing `sample_input.json`.

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"

$visit = Get-Content -Raw sample_input.json | ConvertFrom-Json
$single = @{ visit = $visit } | ConvertTo-Json -Depth 5
Invoke-RestMethod "$base/predict" -Method Post -ContentType "application/json" -Body $single

$second = Get-Content -Raw sample_input.json | ConvertFrom-Json
$second.visit_number = 2
$batch = @{ visits = @($visit, $second) } | ConvertTo-Json -Depth 5
Invoke-RestMethod "$base/predict_batch" -Method Post -ContentType "application/json" -Body $batch
```

| Method | Endpoint         | Input          | Output              |
| ------ | ---------------- | -------------- | ------------------- |
| GET    | `/health`        | None           | Model status        |
| POST   | `/predict`       | `visit` object | One prediction      |
| POST   | `/predict_batch` | `visits` array | `predictions` array |

Check that `model_loaded` is true even when `/health` returns HTTP 200. Batch predictions follow the input order.

To use another model, set `MODEL_PATH` before starting the API or pass `--model` to the CLI. Restart the API after replacing a loaded model.

## Train the model

Place the two Google Analytics exports in `data/`. Both CSV and pandas pickle files are supported.

| File              | Contents                        | Purpose         |
| ----------------- | ------------------------------- | --------------- |
| `ga_sessions.csv` | Visit, campaign and device data | Model features  |
| `ga_hits.csv`     | Session IDs and event actions   | Training labels |

The training script joins the files on `session_id` and reads `event_action` from the hits CSV in chunks of one million rows.

[Training](sberauto_ml_service/sberauto_ml_service/src/train.py) keeps one row per session. A session gets label `1` if any hit matches one of the eight events in [TARGET_ACTIONS](sberauto_ml_service/sberauto_ml_service/src/features.py). All other sessions get label `0`. The model uses session attributes only. Neither identifiers nor hit events enter the feature matrix.

Training and inference share the same feature code. It extracts time and screen dimensions and creates indicators for traffic channels, mobile devices, and location. The pipeline one-hot encodes categorical features, scales numeric features, and fits logistic regression using `SGDClassifier` with L2 regularization.

The following command saves a new model and metrics separately so the included files remain available.

```powershell
python -m src.train --sessions data/ga_sessions.csv --hits data/ga_hits.csv --model-out models/retrained.pkl --metrics-out models/retrained_metrics.json
python -m src.predict --model models/retrained.pkl --json sample_input.json
```

For a quicker training run, add `--sample 50000`. Sampling happens after label creation, so the script still scans the full hits file.

## Model performance

The [saved run](sberauto_ml_service/sberauto_ml_service/models/metrics.json) used 1,860,042 sessions. Only 2.70% contained a target action. The default stratified 80/20 split reserved 372,009 sessions for evaluation.

| Metric            |   Value |
| ----------------- | ------: |
| ROC AUC           |  0.6862 |
| Average precision |  0.0596 |

**Positive-class results at a decision threshold of 0.77**

| Metric            |   Value |
| ----------------- | ------: |
| Precision         |   7.61% |
| Recall            |  17.82% |
| F1 score          |  0.1066 |

At this cutoff, about 8 in 100 flagged sessions contained a target action. The model identified about 18% of all sessions with a target action.

The training script selects the cutoff that maximizes F1 on the same split used to report these results. This can make threshold-dependent metrics optimistic. For a deployment decision, tune the cutoff on a validation set and evaluate it on a separate, later period.
