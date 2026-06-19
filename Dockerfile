FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY req.txt /app/

RUN pip install --no-cache-dir -r req.txt

COPY . /app/

EXPOSE 8000 8001
