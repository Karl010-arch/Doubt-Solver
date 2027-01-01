FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-cloud.txt requirements-media.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt -r requirements-media.txt
COPY backend ./backend
COPY frontend ./frontend
COPY moderate.py ./moderate.py
RUN useradd --create-home --uid 10001 nexus && mkdir /app/data && chown -R nexus:nexus /app
USER nexus
ENV DOUBT_AI=0
EXPOSE 8000
CMD ["uvicorn","backend.main:app","--host","0.0.0.0","--port","8000"]

