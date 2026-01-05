# Admin Review Queue + Auto Learning

Minimal pipeline to retrain a drug+step model from admin-reviewed cases.

## Project layout
- `ml/feature_builder.py` : numeric feature extraction
- `ml/export_reviewed_dataset.py` : build training CSV from admin-reviewed cases
- `ml/train.py` : train multiclass model (combined `drug|step` label)
- `ml/predict.py` : inference for a single case JSON
- `ml/retrain_job.py` : retrain + auto-promote
- `ml/versioning.py` : version helpers

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## 1) Export admin-reviewed dataset
Accepts JSON (Mongo export) or CSV.
```bash
python3 -m ml.export_reviewed_dataset \
  --input /path/to/admin_reviewed_cases.json \
  --output ml/processed/admin_reviewed.csv
```

Only cases with `adminDecision` in `ACCEPTED` or `CORRECTED` are used.

## 2) Train v1 model
```bash
python3 -m ml.train \
  --data ml/processed/admin_reviewed.csv \
  --output models/v1.0.0
```

## 3) Predict a single case
```bash
python3 -m ml.predict \
  --case path/to/case.json \
  --models-dir models
```

Example `case.json`:
```json
{
  "patientAge": 42,
  "gender": "female",
  "uct": {"totalScore": 9},
  "aect": {"totalScore": 4},
  "confidencePredictedDrugStep": 0.71,
  "shapScores": [
    {"feature": "IgE", "contribution": 0.12},
    {"feature": "CRP", "contribution": -0.08}
  ],
  "risks": [
    {"riskType": "drug_allergy", "riskLevel": "high", "riskScore": 0.7}
  ]
}
```

## 4) Retrain job
```bash
python3 -m ml.retrain_job \
  --data ml/processed/admin_reviewed.csv \
  --models-dir models \
  --min-new 50
```

## 5) Python service endpoint (for Spring Boot trigger)
Run the FastAPI service:
```bash
python3 -m uvicorn ml.service:app --host 0.0.0.0 --port 8000
```

Spring Boot can call:
```
POST http://<python-host>:8000/retrain
```
with a JSON array of admin-reviewed case documents in the request body.

## Label rules
- `adminDecision == ACCEPTED`: use `predictedDrug` + `predictedStep`
- `adminDecision == CORRECTED`: use `correctedDrug` + `correctedStep` (fallback to predicted if missing)
- `REJECTED` cases are excluded

## Notes
- This trains a single multiclass label `drug|step` and returns both at inference.
- Missing fields are handled gracefully and filled as nulls.
- Model is promoted only if macro-F1 or step accuracy improves.
