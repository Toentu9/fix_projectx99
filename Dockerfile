FROM python:3.11-slim

# Tesseract OCR + dữ liệu tiếng Việt/Anh
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces khuyến nghị chạy bằng user thường (uid 1000)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OMP_THREAD_LIMIT=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .

# Hugging Face dùng cổng 7860; Render tự đặt biến PORT.
# 1 worker (OCR nặng), nhiều luồng; timeout dài vì mỗi ảnh mất vài chục giây.
EXPOSE 7860
CMD gunicorn -b 0.0.0.0:${PORT:-7860} -w 1 --threads 2 --timeout 600 app:app
