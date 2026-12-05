export PYTHONPATH := .

install:   ; pip install -r requirements.txt
data:      ; python -m src.data.download
demo-data: ; python -m scripts.make_synthetic   # synthetic data, NOT for reporting results
train:     ; python -m src.models.train
explain:   ; python -m src.models.explain
test:      ; pytest -q
api:       ; uvicorn api.main:app --reload
app:       ; streamlit run app/streamlit_app.py
mlflow-ui: ; mlflow ui --backend-store-uri sqlite:///mlflow.db
leakage:   ; python -m tp.leakage_demo
