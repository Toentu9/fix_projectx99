"""
Giao diện Streamlit cho web OCR báo thể thao.

Chạy thử:  streamlit run streamlit_app.py
"""
import io
import os
import threading
import time
from urllib.parse import quote_plus

# Đặt trước khi gọi Tesseract: tránh các tiến trình OCR song song tranh nhau CPU
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from core.article import parse_article
from core.keywords import extract_keywords
from core.ocr_engine import check_tesseract, run_ocr
from core.search import find_article_links

MAX_SIDE = 3200

st.set_page_config(page_title="OCR báo thể thao", layout="wide")


@st.cache_resource
def ocr_lock():
    """Khóa dùng chung cho mọi người truy cập: xử lý lần lượt từng ảnh."""
    return threading.Semaphore(1)


def load_image(data):
    """Bytes ảnh -> BGR; tự xoay theo EXIF."""
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    w, h = pil.size
    s = MAX_SIDE / max(w, h)
    if s < 1:
        pil = pil.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


@st.cache_data(show_spinner=False, max_entries=5)
def analyze_image(data):
    """OCR + phân tích bài + từ khóa (có cache để không OCR lại cùng một ảnh)."""
    img = load_image(data)
    with ocr_lock():
        t0 = time.time()
        ocr = run_ocr(img)
        art = parse_article(ocr["lines"], ocr["image"])
        seconds = round(time.time() - t0, 1)
    kw = extract_keywords(art["title"], art["header"], art["body"])
    text = "\n".join(l["text"] for l in ocr["lines"] if l["conf"] >= 60 and len(l["text"]) > 2)
    return {"page": ocr["image"], "info": ocr["info"], "art": art, "kw": kw,
            "text": text, "seconds": seconds}


def manual_search(title):
    """Nút mở trang tìm kiếm trên trình duyệt của người dùng (không bị chặn IP máy chủ)."""
    if not title:
        return
    q = quote_plus(title)
    st.caption("Tìm thủ công theo tiêu đề:")
    cols = st.columns(3)
    cols[0].link_button("Google", f"https://www.google.com/search?q={q}")
    cols[1].link_button("Bing", f"https://www.bing.com/search?q={q}")
    cols[2].link_button("Cốc Cốc", f"https://coccoc.com/search?query={q}")


def show_links(links):
    results = [r for r in links["results"] if r["score"] >= 0.25]
    if not results:
        st.warning("Không tìm thấy bài báo phù hợp.")
    with st.expander("Truy vấn đã dùng"):
        st.text("\n".join(links["queries"]) or "(không có)")
        st.text(f"Nguồn tìm kiếm: {links['backend'] or 'không có'}")
    for i, r in enumerate(results):
        with st.container(border=True):
            if i == 0 and links["best"]:
                st.success("Khớp nhất")
            st.text(r.get("page_title") or r.get("title") or "(không có tiêu đề)")
            st.caption(f"{r['confidence']} · điểm {r['score']} · {r['domain']}")
            if r["url"].startswith(("http://", "https://")):
                st.link_button("Mở bài báo", r["url"])
    if links["notes"]:
        st.caption(" | ".join(links["notes"]))


st.title("OCR báo thể thao")
st.caption("Ảnh chụp trang báo → văn bản → từ khóa → link bài báo gốc")

problem = check_tesseract()
if problem:
    st.error(problem)
    st.stop()

file = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png", "webp"])
do_search = st.checkbox("Tìm link bài báo (cần Internet)", value=True)
do_verify = st.checkbox("Mở thử link để kiểm chứng", value=True)

if file is None:
    st.stop()

data = file.getvalue()
st.image(data, width=300)

key = (file.file_id, do_search, do_verify)
if st.button("Phân tích", type="primary"):
    try:
        with st.spinner("Đang OCR... (thường mất vài chục giây)"):
            res = analyze_image(data)
        links = None
        if do_search:
            with st.spinner("Đang tìm bài báo..."):
                links = find_article_links(res["art"], res["kw"], verify=do_verify)
        st.session_state["result"] = (key, res, links)
    except Exception as e:
        st.error(f"Lỗi xử lý ảnh: {e}")

# Giữ kết quả trong session để không mất khi trang chạy lại (vd. bấm nút tải file)
saved = st.session_state.get("result")
if not saved or saved[0] != key:
    st.stop()
_, res, links = saved
art = res["art"]

if links is not None:
    st.subheader("Link bài báo liên quan nhất")
    show_links(links)
    manual_search(art["title"])

st.subheader("Từ khóa chính")
st.text(", ".join(k["keyword"] for k in res["kw"]["keywords"]) or "(không có)")

left, right = st.columns(2)
with left:
    st.subheader("Thông tin bài báo")
    st.text(
        f"Tiêu đề: {art['title']}\n"
        f"Tên báo: {art['source'] or '(không rõ)'}\n"
        f"Ngày đăng: {art['date'] or '(không rõ)'}"
    )
    st.text_area("Văn bản trích xuất", res["text"], height=300)
    st.download_button("Tải file .txt", res["text"], "ketqua.txt")
with right:
    st.subheader("Ảnh sau khi chỉnh sửa")
    st.image(res["page"])
    info = res["info"]
    st.caption(f"Xoay {info['rotate']}°, lật gương: {'có' if info['mirror'] else 'không'}, "
               f"chỉnh nghiêng {info['skew']}°, thời gian OCR {res['seconds']}s")
