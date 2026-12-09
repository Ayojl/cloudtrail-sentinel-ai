FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-verify that trained models & evaluation artifacts exist
RUN python scripts/build_all.py

EXPOSE 8000 8501
