FROM python:3.11-slim

# Tesseract OCR + dữ liệu tiếng Việt/Anh
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

ENV PYTHONUNBUFFERED=1
# 1 worker (OCR rất nặng CPU/RAM), nhiều luồng; timeout dài vì mỗi ảnh mất 10-30 giây
CMD gunicorn -b 0.0.0.0:${PORT:-10000} -w 1 --threads 2 --timeout 180 app:app
