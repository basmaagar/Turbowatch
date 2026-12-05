# Predictive Maintenance – C-MAPSS (FD001)

EMSI Casablanca – 5IIR – Projet 5. Team: Basma Garnoui, Salma Ammar, Fakhereddine Jadib.
**Decision-support tool: the final decision belongs to the maintenance technician.**

Two tasks on NASA C-MAPSS turbofan data: **RUL regression** (remaining useful life, capped at 125 cycles)
and **imminent-failure classification** (RUL ≤ N = 30 cycles).

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # + requirements-dev.txt for notebooks
make data          # downloads C-MAPSS + AI4I (or place train/test/RUL_FD001.txt in data/raw/)
make train         # CV + MLflow logging + one-shot test evaluation -> models/
make explain       # SHAP figure -> docs/shap_summary.png
make test          # pytest
make api           # http://localhost:8000/docs
make app           # http://localhost:8501 (API must be running)
make mlflow-ui     # experiment tracking + model registry
docker compose up --build   # api + streamlit + mlflow (after `make train`)
```
No internet / no real data yet? `make demo-data` generates **synthetic** FD001-like files so you can run
everything. Never report results obtained on synthetic data.

## Pipeline
| Stage | Where | Notes |
|---|---|---|
| Targets | `src/data/load.py` | RUL capped at 125; `imminent_failure = RUL <= N` |
| Features | `src/features/build.py` | drop constant sensors (decided on train), rolling mean/std/slope over 5/10/30 cycles. **Causal**: same function in training and serving |
| Training | `src/models/train.py` | RF + XGBoost vs baselines, `GroupKFold` by engine, scaler inside the Pipeline, class weights for imbalance, threshold chosen on out-of-fold predictions for recall ≥ 0.80, test set used **once** at the end |
| Tracking | MLflow (SQLite `mlflow.db`) | params, CV metrics, test metrics, registered models |
| Serving | `api/main.py` | `/health`, `/model/info`, `/predict/rul`, `/predict/failure`, `/predict/batch`; Pydantic validation → 422 |
| UI | `app/streamlit_app.py`, `app/theme.py`, `.streamlit/config.toml` | French blueprint-style dashboard: Données, Indicateurs (metrics, predicted vs actual RUL, risk distribution, SHAP), Prédiction (traffic-light risk) |
| Explainability | `src/models/explain.py` | global SHAP on the RUL model |
| Leakage TP | `tp/leakage_demo.py` | row split vs engine split |

API example (send the last ≥ 30 cycles of one engine):
```bash
curl -X POST localhost:8000/predict/failure -H 'Content-Type: application/json' -d @engine.json
```

## Evaluation notes
- RUL metrics: RMSE, MAE and the asymmetric NASA score (late predictions penalised more). Test RUL is capped at
  125 for consistency with the training target.
- Failure metrics: PR-AUC, recall, precision, F1 at the chosen threshold (accuracy is not informative here).

## Not done yet (see docs/ROADMAP.md)
AI4I second dataset, drift detection, cost-based decision layer, MLOps retraining loop, course support and slides,
TP corrigé.

## Git workflow
One branch per feature, pull request + cross review before merging to `main`; CI (`pytest`) must be green.

## Interface
Streamlit, in French. If port 8000 is busy: `uvicorn api.main:app --port 8010` then `$env:API_URL="http://localhost:8010"` before `streamlit run app/streamlit_app.py`.