FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY lib/ ./lib/
COPY iso-639-1.csv .

ENV PYTHONUNBUFFERED=1

CMD ["python", "lib/train.py", "--data", "data"]
