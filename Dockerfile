FROM python:3.11-slim

LABEL maintainer="text-classification-scikit-learn"
LABEL description="Language classification using scikit-learn"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY lib/ ./lib/
COPY iso-639-1.csv .
COPY iso-639-1-all.csv .
COPY scripts/entrypoint.sh /app/entrypoint.sh

RUN mkdir -p /app/data

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

RUN chmod +x /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["--help"]
