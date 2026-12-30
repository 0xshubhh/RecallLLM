FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY recall_llm ./recall_llm
EXPOSE 8000
CMD ["uvicorn", "recall_llm.main:app", "--host", "0.0.0.0", "--port", "8000"]
