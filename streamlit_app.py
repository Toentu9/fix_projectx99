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


def manual_search(art, kw):
    """Link mở trang tìm kiếm trên trình duyệt người dùng (không phụ thuộc máy chủ)."""
    words = " ".join(k["keyword"] for k in kw["keywords"][:4])
    query = art["title"] or words
    if not query:
        return
    st.markdown("**Tìm bài liên quan trên các nguồn** (bấm để mở trang kết quả)")
    st.caption(f"Từ khóa tìm: {query}")
    sources = [("Google", ""), ("Google Tin tức", None), ("Dân trí", "dantri.com.vn"),
               ("Tuổi Trẻ", "tuoitre.vn"), ("VnExpress", "vnexpress.net"),
               ("Thanh Niên", "thanhnien.vn")]
    cols = st.columns(3)
    for i, (name, site) in enumerate(sources):
        if site is None:
            url = f"https://news.google.com/search?q={quote_plus(query)}&hl=vi&gl=VN&ceid=VN:vi"
        else:
            q = f"{query} site:{site}" if site else query
            url = f"https://www.google.com/search?q={quote_plus(q)}"
        cols[i % 3].link_button(name, url, use_container_width=True)
    if words and words != query:
        st.link_button("Tìm theo từ khóa", f"https://www.google.com/search?q={quote_plus(words)}")


def show_links(links):
    results = links["results"]
    if not results:
        st.warning("Máy chủ chưa lấy được bài nào tự động. Hãy dùng các nút tìm bên dưới.")
    elif results[0]["score"] < 0.25:
        st.warning("Chỉ tìm được các bài có thể liên quan, độ tin cậy thấp.")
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

# Đọc API key từ Secrets (kể cả khi lỡ đặt trong một mục [..]) và báo trạng thái
def load_key(name):
    try:
        value = st.secrets.get(name) or next(
            (v[name] for v in st.secrets.values() if hasattr(v, "keys") and name in v), None)
    except Exception:   # chưa có Secrets
        value = None
    if value:
        os.environ[name] = str(value).strip()
    return bool(os.getenv(name))


found = [n for n in ("SERPER_API_KEY", "TAVILY_API_KEY") if load_key(n)]
if found:
    st.caption("Đã nhận API key: " + ", ".join(found))
else:
    st.warning("Chưa có SERPER_API_KEY trong Secrets nên app chỉ dùng được nguồn miễn phí.")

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
    manual_search(art, res["kw"])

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
