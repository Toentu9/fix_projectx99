"""
OCR trang báo chụp bằng điện thoại.

Quy trình:
  preprocess (cắt + nắn trang) -> chỉnh nghiêng -> thử các hướng (xoay 0/180, lật gương)
  -> chọn hướng cho OCR tốt nhất -> OCR toàn trang -> gom thành dòng, lọc nhiễu
"""
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from .preprocess import preprocess, rotate

LANG = "vie+eng"

# --- Cấu hình Tesseract (Windows thường không có trong PATH) ---------------------------------
_cmd = os.getenv("TESSERACT_CMD")
if not _cmd and not shutil.which("tesseract"):
    for guess in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                  r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if os.path.exists(guess):
            _cmd = guess
            break
if _cmd:
    pytesseract.pytesseract.tesseract_cmd = _cmd

# Nếu bạn đặt model tiếng Việt chính xác hơn (tessdata_best) vào thư mục ./tessdata thì dùng nó
_local = Path(__file__).resolve().parent.parent / "tessdata"
if (_local / "vie.traineddata").exists():
    os.environ["TESSDATA_PREFIX"] = str(_local)


def check_tesseract():
    """Trả về chuỗi mô tả lỗi cài đặt, hoặc None nếu ổn."""
    try:
        langs = set(pytesseract.get_languages(config=""))
    except Exception as e:
        return ("Không chạy được Tesseract (%s). Hãy cài Tesseract OCR và/hoặc đặt biến môi trường "
                "TESSERACT_CMD trỏ tới tesseract.exe." % e)
    missing = [l for l in ("vie", "eng") if l not in langs]
    if missing:
        return ("Tesseract thiếu dữ liệu ngôn ngữ: %s. Tải vie.traineddata và đặt vào thư mục ./tessdata "
                "(xem README)." % ", ".join(missing))
    return None


# ----------------------------------------------------------------- chỉnh nghiêng
def estimate_skew(gray, max_angle=12.0):
    """Ước lượng góc nghiêng (độ) của các dòng chữ bằng profile chiếu ngang."""
    h, w = gray.shape
    s = 900.0 / max(h, w)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 25, 12)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    hh, ww = bw.shape
    center = (ww / 2, hh / 2)

    def score(angle):
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        r = cv2.warpAffine(bw, M, (ww, hh), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=1).astype(np.float64)
        return np.var(np.diff(prof))

    coarse = np.arange(-max_angle, max_angle + 0.01, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1.0, best + 1.01, 0.2)
    return float(max(fine, key=score))


def rotate_small(img, angle, border=255):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# ----------------------------------------------------------------- chọn hướng
def _orientation_score(gray):
    """Điểm = số từ chữ cái dài >=3 ký tự có độ tin cậy cao (ảnh thu nhỏ, chỉ dùng 'eng' cho nhanh)."""
    h, w = gray.shape
    s = 1000.0 / max(h, w)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    d = pytesseract.image_to_data(small, lang="eng", config="--psm 6 --oem 1",
                                  output_type=Output.DICT)
    score = 0.0
    for t, c in zip(d["text"], d["conf"]):
        t = t.strip()
        if len(t) >= 3 and float(c) > 60 and re.fullmatch(r"[^\W\d_]+", t):
            score += float(c) / 100.0 * min(len(t), 8)
    return score


def pick_orientation(gray):
    """
    Trả về (ảnh đã đúng hướng, mô tả). Thử lật gương x xoay 180 trước (vì trang đã được
    nắn thành khổ đứng), nếu điểm quá thấp thì thử thêm xoay 90/270. Chạy song song.
    """
    def variants(rots):
        for mirror in (False, True):
            base = cv2.flip(gray, 1) if mirror else gray
            for k in rots:
                yield rotate(base, k), {"rotate": k * 90, "mirror": mirror}

    def evaluate(vs):
        with ThreadPoolExecutor(max_workers=4) as ex:
            scores = list(ex.map(lambda v: _orientation_score(v[0]), vs))
        return [(sc, v[0], v[1]) for sc, v in zip(scores, vs)]

    cands = evaluate(list(variants((0, 2))))
    best = max(cands, key=lambda x: x[0])
    if best[0] < 25:  # có vẻ sai hướng hoàn toàn -> thử thêm 90/270
        cands += evaluate(list(variants((1, 3))))
        best = max(cands, key=lambda x: x[0])
    return best[1], {**best[2], "score": round(best[0], 1)}


# ----------------------------------------------------------------- OCR đầy đủ
def ocr_lines(gray):
    """OCR toàn trang, trả về danh sách dòng [{text, conf, top, left, height, ...}]."""
    d = pytesseract.image_to_data(gray, lang=LANG, config="--psm 3 --oem 1",
                                  output_type=Output.DICT)
    lines = {}
    for i, txt in enumerate(d["text"]):
        txt = txt.strip()
        conf = float(d["conf"][i])
        if not txt or conf < 0:
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        lines.setdefault(key, []).append(
            (d["left"][i], d["top"][i], d["width"][i], d["height"][i], conf, txt))
    out = []
    for words in lines.values():
        words.sort(key=lambda x: x[0])
        # chỉ giữ từ có độ tin cậy tối thiểu để loại rác từ vùng ảnh
        good = [w for w in words if w[4] >= 40]
        if not good:
            continue
        text = " ".join(w[5] for w in good)
        hs = sorted(w[3] for w in good)
        out.append({
            "text": text,
            "conf": float(np.mean([w[4] for w in good])),
            "left": min(w[0] for w in good),
            "top": min(w[1] for w in good),
            "right": max(w[0] + w[2] for w in good),
            "bottom": max(w[1] + w[3] for w in good),
            "height": hs[len(hs) // 2],  # chiều cao chữ trung vị (px)
            "n_words": len(good),
            "words": [(w[5], w[4]) for w in good],  # (từ, độ tin cậy)
        })
    out.sort(key=lambda l: l["top"])
    return out


def run_ocr(img_bgr):
    """Hàm chính: ảnh BGR -> kết quả OCR có cấu trúc."""
    pre = preprocess(img_bgr)
    gray = pre["page_gray"]

    angle = estimate_skew(gray)
    gray = rotate_small(gray, angle)

    oriented, info = pick_orientation(gray)
    # chỉnh nghiêng lần nữa sau khi đã đúng hướng (loại sai số còn lại)
    a2 = estimate_skew(oriented, max_angle=15.0)
    if abs(a2) > 0.2:
        oriented = rotate_small(oriented, a2)
    info["skew"] = round(angle + a2, 2)
    info["page_detected"] = pre["found_page"]

    lines = ocr_lines(oriented)
    return {"lines": lines, "image": oriented, "info": info}


def reread_box(gray, box, psm=6, scale=1.6, pad=8):
    """
    Đọc lại một vùng (vd. dòng tiêu đề) ở độ phóng đại cao hơn để chính xác hơn.
    box = (left, top, right, bottom). Trả về (text, độ tin cậy trung bình, [(từ, conf), ...]).
    """
    h, w = gray.shape
    l, t, r, b = box
    crop = gray[max(0, t - pad):min(h, b + pad), max(0, l - pad):min(w, r + pad)]
    if crop.size == 0:
        return "", 0.0, []
    best = ("", 0.0, [])
    for sc in (1.0, scale):
        img = crop if sc == 1.0 else cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        img = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        d = pytesseract.image_to_data(img, lang=LANG, config=f"--psm {psm} --oem 1",
                                      output_type=Output.DICT)
        ws = [(t_.strip(), float(c)) for t_, c in zip(d["text"], d["conf"])
              if t_.strip() and float(c) >= 0]
        if not ws:
            continue
        conf = float(np.mean([c for _, c in ws]))
        if conf > best[1]:
            best = (" ".join(t_ for t_, _ in ws), conf, ws)
    return best


def ocr_strip(gray, y0, y1, scale=1.5, psm=6):
    """OCR một dải ngang của trang (y0,y1 là tỉ lệ 0..1). Trả về danh sách dòng văn bản."""
    h = gray.shape[0]
    crop = gray[int(y0 * h):int(y1 * h)]
    if crop.size == 0:
        return []
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    txt = pytesseract.image_to_string(crop, lang=LANG, config=f"--psm {psm} --oem 1")
    return [ln.strip() for ln in txt.splitlines() if ln.strip()]
