"""
Web OCR báo thể thao: ảnh chụp trang báo -> văn bản -> từ khóa -> link bài báo gốc.

Chạy:  python app.py   rồi mở http://127.0.0.1:5000
"""
import base64
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

from core.ocr_engine import run_ocr, check_tesseract
from core.article import parse_article
from core.keywords import extract_keywords
from core.search import find_article_links

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB
_ocr_lock = threading.Semaphore(1)  # Tesseract rất nặng CPU: xử lý lần lượt từng ảnh

MAX_SIDE = 3200


def load_image(file_storage):
    """Đọc ảnh upload -> BGR; tự xoay theo EXIF (ảnh chụp điện thoại hay bị nghiêng 90 độ)."""
    pil = Image.open(file_storage.stream)
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    w, h = pil.size
    s = MAX_SIDE / max(w, h)
    if s < 1:
        pil = pil.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def to_data_url(img, max_side=1100, quality=80):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    f = request.files.get("image")
    if not f:
        return jsonify({"error": "Chưa chọn ảnh."}), 400
    try:
        img = load_image(f)
    except Exception:
        return jsonify({"error": "Không đọc được file ảnh (hỗ trợ JPG/PNG/WEBP)."}), 400

    do_search = request.form.get("search", "1") == "1"
    do_verify = request.form.get("verify", "1") == "1"
    timings = {}
    try:
        with _ocr_lock:
            t0 = time.time()
            ocr = run_ocr(img)
            timings["ocr"] = round(time.time() - t0, 1)

            t0 = time.time()
            art = parse_article(ocr["lines"], ocr["image"])
            timings["phan_tich_bai"] = round(time.time() - t0, 1)
    except Exception as e:
        return jsonify({"error": f"Lỗi OCR: {e}"}), 500

    t0 = time.time()
    kw = extract_keywords(art["title"], art["header"], art["body"])
    timings["tu_khoa"] = round(time.time() - t0, 1)

    links = {"best": None, "results": [], "queries": [], "backend": None, "notes": []}
    if do_search:
        t0 = time.time()
        links = find_article_links(art, kw, verify=do_verify)
        timings["tim_link"] = round(time.time() - t0, 1)

    text_lines = [l["text"] for l in ocr["lines"] if l["conf"] >= 60 and len(l["text"]) > 2]
    return jsonify({
        "page_image": to_data_url(ocr["image"]),
        "orientation": ocr["info"],
        "article": {
            "title": art["title"], "title_confidence": art["title_conf"], "title_method": art["title_method"],
            "header": art["header"], "source": art["source"], "source_domain": art["source_domain"],
            "date": art["date"], "url_on_page": art["url_text"], "url_parsed": art["url"],
        },
        "full_text": "\n".join(text_lines),
        "keywords": kw["keywords"],
        "search_query": kw["query"],
        "links": links,
        "timings": timings,
    })


if __name__ == "__main__":
    problem = check_tesseract()
    if problem:
        print("\n[LỖI CÀI ĐẶT] " + problem + "\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
