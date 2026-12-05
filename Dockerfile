FROM python:3.11-slim
WORKDIR /app
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
# libgomp1 is required by xgboost / scikit-learn on slim images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY api ./api
COPY app ./app
COPY scripts ./scripts
COPY .streamlit ./.streamlit
EXPOSE 8000 8501 5000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]