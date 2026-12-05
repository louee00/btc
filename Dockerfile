FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PORT=8050

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8050
CMD gunicorn app:server --workers 1 --threads 4 --timeout 90 --bind 0.0.0.0:${PORT}
