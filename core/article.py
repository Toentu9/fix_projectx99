"""
Hiểu cấu trúc một trang báo in (Dân trí, Tuổi Trẻ, VnExpress, Thanh Niên, ...) từ các dòng OCR:
  - header : dòng nhỏ đầu trang "Tiêu đề bài | Tên báo" (do trình duyệt tự in khi in trang)
  - title  : tiêu đề thật của bài (chữ đậm, to) - được định vị nhờ đối chiếu với header
  - source : tên báo
  - url    : đường link in ở chân trang (tách domain, slug, ID bài)
  - date   : ngày đăng
  - body   : thân bài
"""
import re
import unicodedata
from difflib import SequenceMatcher

import cv2
import numpy as np

from .ocr_engine import reread_box, ocr_strip

SOURCES = {
    "dantri": ("dantri.com.vn", ["dantri", "dân trí", "dan tri", "dân tri"]),
    "tuoitre": ("tuoitre.vn", ["tuoitre", "tuổi trẻ", "tuoi tre", "tuổi tre"]),
    "vnexpress": ("vnexpress.net", ["vnexpress"]),
    "thanhnien": ("thanhnien.vn", ["thanhnien", "thanh niên"]),
    "vietnamnet": ("vietnamnet.vn", ["vietnamnet"]),
    "znews": ("znews.vn", ["znews", "zing"]),
    "laodong": ("laodong.vn", ["laodong", "lao động"]),
    "bongdaplus": ("bongdaplus.vn", ["bongdaplus", "bóng đá +", "bongda+"]),
}


# ----------------------------------------------------------------- tiện ích văn bản
def strip_accents(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def norm_key(s):
    """Dạng so khớp: bỏ dấu, chữ thường, chỉ giữ chữ-số."""
    return re.sub(r"[^a-z0-9 ]+", " ", strip_accents(s).lower()).split()


def _best_match(w, tokens):
    return max((SequenceMatcher(None, w, v).ratio() for v in tokens), default=0.0)


def coverage(a, b, thr=0.75):
    """Tỉ lệ từ của a xuất hiện (so khớp mờ) trong b."""
    ta, tb = norm_key(a), norm_key(b)
    if not ta or not tb:
        return 0.0
    return sum(_best_match(w, tb) >= thr for w in ta) / len(ta)


def token_sim(a, b):
    """Độ giống 2 chuỗi 0..1 (F-measure của hai chiều coverage), chịu lỗi OCR."""
    p, r = coverage(a, b), coverage(b, a)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _is_noise_line(text):
    t = text.strip()
    if len(t) < 3:
        return True
    return sum(c.isalpha() for c in t) < 0.55 * len(t)


DATE_RE = re.compile(r"(Thứ|Thir|Thu|Chủ nhật|Chu nhat)[^\d]{0,12}\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{4}"
                     r"(\s*[-–]\s*\d{1,2}:\d{2})?", re.I)
DATE_ANY = re.compile(r"\b\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*20\d{2}\b")
AUTHOR_RE = re.compile(r"^(Tác|Tac)\s*(giả|gia|già|giá|gid|giã)\b", re.I)
SAPO_RE = re.compile(r"^[(\[]?\s*(Dân|Dan)\s*tr", re.I)
SRC_WORD = r"(Dân|Dan|Tuổi|Tuoi|Thanh|VnExpress|Vietnam|Zing|Lao|Bóng|Thể|Báo)"


# ----------------------------------------------------------------- header (tiêu đề nhỏ đầu trang)
def _clean_header(raw):
    """Bỏ phần giờ in ở đầu ('12/5/26, 8:28 AM') và phần tên báo ở cuối ('| Dân trí')."""
    m = re.search(r"\s*[|Il!¦]\s*" + SRC_WORD, raw)
    text = raw[:m.start()] if m else raw
    toks = text.split()
    while toks and (any(c.isdigit() for c in toks[0]) or toks[0].upper() in ("AM", "PM", "A", "M")
                    or len(re.sub(r"\W", "", toks[0])) < 2 or not re.search(r"[^\W\d_]", toks[0])):
        toks.pop(0)
    return " ".join(toks).strip(" |,.-")


def find_header(gray):
    """OCR dải đầu trang ở độ phóng đại cao; tìm dòng 'Tiêu đề | Tên báo'."""
    best = None
    for y1, sc in ((0.13, 1.5), (0.18, 1.5)):
        for ln in ocr_strip(gray, 0.0, y1, scale=sc, psm=6):
            if re.search(r"[|Il!¦]\s*" + SRC_WORD, ln) and len(ln) > 25:
                cleaned = _clean_header(ln)
                toks = cleaned.split()
                words = [t for t in toks if re.fullmatch(r"[^\W\d_]{2,}\S*", t)]
                if len(words) >= 3 and len(words) >= 0.7 * len(toks):
                    best = cleaned if best is None or len(cleaned) > len(best) else best
        if best:
            break
    return best or ""


# ----------------------------------------------------------------- URL chân trang
KNOWN_DOMAINS = [d for d, _ in SOURCES.values()]


def find_url_text(gray):
    """OCR dải chân trang, gom các dòng giống URL (có thể bị tách thành 2 dòng)."""
    parts = []
    for y0 in (0.88, 0.80, 0.65):
        for ln in ocr_strip(gray, y0, 1.0, scale=1.5, psm=6):
            low = ln.lower()
            long_digits = len(re.sub(r"\D", "", low)) >= 10
            if re.search(r"(htm|nen\b|him|http|tps|print|\.vn|\.com|\.net)", low) and \
                    (low.count("-") >= 2 or "/" in low or long_digits):
                parts.append(ln)
        if parts:
            break
    return " ".join(parts).strip()


def parse_url(url_text):
    """
    Tách domain / slug / ID bài từ chuỗi URL đã OCR (rất hay sai vài ký tự).
    Trả về dict {domain, slug, id, kind} (trường nào không có thì None).
    """
    out = {"raw": url_text, "domain": None, "slug": None, "id": None, "kind": None}
    if not url_text:
        return out
    t = url_text.lower()
    t = re.sub(r"(htm|him|hìm|nim|him|hừm|h1m)\b.*$", "htm", t)      # bỏ phần '1/2' sau đuôi .htm
    t = t.replace("hftps", "https").replace("hitps", "https").replace("nttps", "https")
    t = re.sub(r"(?<=\d)[ .,](?=\d)", "", t)       # ghép dãy số bị tách
    t = t.replace(" ", "")
    # domain: khớp mờ với danh sách báo biết trước
    m = re.search(r"(?:/{1,2}|^)([a-z0-9.\-]{4,30}\.(?:com\.vn|vn|net|com))", t)
    host = m.group(1) if m else ""
    if not host:
        m2 = re.search(r"([a-z]{4,12})(?:\.|,)?(?:com)?(?:\.|,)?vn", t)
        host = m2.group(0) if m2 else ""
    best_d, br = None, 0.0
    for d in KNOWN_DOMAINS:
        r = SequenceMatcher(None, host.replace("www.", ""), d).ratio()
        if r > br:
            best_d, br = d, r
    if best_d and br >= 0.7:
        out["domain"] = best_d
    path = t.split(host, 1)[1] if host and host in t else t
    path = path.strip("/")
    out["kind"] = "print" if "print" in path else "article"
    # Link bản in "print-<17 số>.htm" là của Dân trí (nhận được cả khi tên miền bị cắt mất)
    pm = re.search(r"print-(20\d{15})\.?htm", t)
    if pm and not out["domain"]:
        out["domain"] = "dantri.com.vn"
    # ID = dãy số cuối đường dẫn
    path = re.sub(r"(?<=\d)[ .,](?=\d)", "", path)
    digs = re.findall(r"\d[\d]*", path)
    if digs:
        cand = max(digs, key=len)
        if len(cand) >= 10:
            out["id"] = cand
    # slug (Tuổi Trẻ/VnExpress... có slug trong URL in)
    seg = path.split("/")[-1] if "/" in path else path
    seg = re.sub(r"\.?htm$", "", seg)
    seg = re.sub(r"-?\d{8,}.*$", "", seg)
    if seg.count("-") >= 2 and not seg.startswith("print"):
        out["slug"] = seg.strip("-")
    return out


# ----------------------------------------------------------------- source / date
def detect_source(lines, header_raw="", url_text=""):
    blob = (" ".join(l["text"] for l in lines[:40]) + " " + header_raw + " " + url_text).lower()
    nospace = blob.replace(" ", "")
    for key, (domain, aliases) in SOURCES.items():
        if domain.split(".")[0] in nospace:
            return key
    for key, (domain, aliases) in SOURCES.items():
        if any(a in blob for a in aliases):
            return key
    return None


def find_date(lines):
    for l in lines[:30]:
        m = DATE_RE.search(l["text"])
        if m:
            return m.group(0)
    for l in lines[:30]:
        m = DATE_ANY.search(l["text"])
        if m:
            return m.group(0)
    return ""


# ----------------------------------------------------------------- tìm tiêu đề
def _ink_density(gray, line):
    h, w = gray.shape
    crop = gray[max(0, line["top"]):min(h, line["bottom"]), max(0, line["left"]):min(w, line["right"])]
    if crop.size == 0:
        return 0.0
    thr, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float((crop < thr).mean())


def _title_candidates(lines, page_h, body_h):
    def bad(l):
        t = l["text"]
        return bool(AUTHOR_RE.match(t) or DATE_RE.search(t) or DATE_ANY.search(t)
                    or SAPO_RE.match(t) or re.search(r"\|\s*" + SRC_WORD, t)
                    or re.search(r"[|¦]\s*\S{1,6}(\s\S{1,6})?\s*$", t))

    c = [l for l in lines if l["top"] < 0.5 * page_h and l["conf"] >= 50
         and not _is_noise_line(l["text"]) and l["height"] >= 0.85 * body_h
         and l["height"] <= 3.5 * body_h and not bad(l)]
    c.sort(key=lambda l: l["top"])
    return c


def find_title_by_header(cands, header):
    """Cửa sổ 1-3 dòng liên tiếp có nội dung khớp header nhất."""
    best, best_s = None, 0.0
    for i in range(len(cands)):
        for n in (1, 2, 3):
            win = cands[i:i + n]
            if len(win) < n:
                break
            # các dòng phải liền nhau (khoảng cách nhỏ)
            if any(win[k + 1]["top"] - win[k]["bottom"] > 1.6 * win[k]["height"] for k in range(n - 1)):
                break
            s = token_sim(header, " ".join(l["text"] for l in win))
            if s > best_s + 1e-6:
                best, best_s = win, s
    return (best, best_s) if best_s >= 0.55 else (None, best_s)


def merge_readings(first_words, re_words):
    """
    Ghép hai lần đọc cùng một vùng: giữ thứ tự từ của lần 1; ở chỗ hai bản khác nhau (cùng số từ)
    thì chọn từ có độ tin cậy cao hơn. Tránh việc đọc lại bị lẫn thứ tự khi vùng còn nghiêng.
    """
    a = [w for w, _ in first_words]
    b = [w for w, _ in re_words]
    ka = [strip_accents(w.lower()) for w in a]
    kb = [strip_accents(w.lower()) for w in b]
    out = list(first_words)
    sm = SequenceMatcher(None, ka, kb, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("equal", "replace") and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):
                if re_words[j1 + k][1] > out[i1 + k][1] + 3:
                    out[i1 + k] = re_words[j1 + k]
    return " ".join(w for w, _ in out), float(np.mean([c for _, c in out])) if out else 0.0


def find_title_by_anchor(lines, gray, page_h, body_h):
    """Báo Dân trí: tiêu đề nằm ngay dưới dòng 'Tác giả: ...'. Lấy tối đa 3 dòng cùng cỡ chữ liền kề."""
    ls = sorted([l for l in lines if l["top"] < 0.5 * page_h], key=lambda l: l["top"])
    idx = next((i for i, l in enumerate(ls) if AUTHOR_RE.match(l["text"].strip())), None)
    if idx is None:
        return None
    out = []
    for l in ls[idx + 1:]:
        t = l["text"].strip()
        ok = (l["height"] >= 0.9 * body_h and l["conf"] >= 50 and not _is_noise_line(t)
              and not SAPO_RE.match(t) and not DATE_RE.search(t) and "|" not in t)
        if not ok:
            if out:
                break
            continue
        if out:
            last = out[-1]
            if (l["top"] - last["bottom"] > 1.2 * last["height"]
                    or abs(l["height"] - last["height"]) > 0.15 * last["height"]
                    or _ink_density(gray, l) < 0.85 * _ink_density(gray, last)   # sapo không đậm bằng tiêu đề
                    or l["n_words"] > 0.7 * last["n_words"]):                      # dòng xuống hàng thường ngắn hơn
                break
        out.append(l)
        if len(out) == 3:
            break
    if not out or sum(l["n_words"] for l in out) < 3:
        return None
    return out


def find_title_heuristic(cands, gray, body_h):
    """Không có header: chọn cụm dòng chữ to, đậm, dài vừa phải (<=3 dòng), nằm cao trên trang."""
    page_h = gray.shape[0]
    cands = [l for l in cands
             if l["n_words"] >= 2 and "|" not in l["text"]
             and _ink_density(gray, l) < 0.40]        # loại thanh nền đen chữ trắng (logo, nhãn chuyên mục)
    if not cands:
        return None
    dens = {id(l): _ink_density(gray, l) for l in cands}
    med_d = float(np.median(list(dens.values()))) or 1e-6
    clusters = []
    for l in cands:
        if clusters:
            last = clusters[-1][-1]
            if (0 <= l["top"] - last["bottom"] <= 1.2 * last["height"]
                    and abs(l["height"] - last["height"]) <= 0.15 * last["height"]
                    and dens[id(l)] >= 0.85 * dens[id(last)]):
                clusters[-1].append(l)
                continue
        clusters.append([l])
    best, bs = None, -1
    for cl in clusters:
        first = cl[0]["text"].lstrip()
        n_words = sum(l["n_words"] for l in cl)
        if len(cl) > 3 or n_words < 4 or not (first[:1].isupper() or first[:1].isdigit()):
            continue                                    # tiêu đề bắt đầu bằng chữ hoa, >=4 từ
        h = np.mean([l["height"] for l in cl])
        d = np.mean([dens[id(l)] for l in cl])
        conf = np.mean([l["conf"] for l in cl]) / 100.0
        score = (h / body_h) * (d / med_d) * conf
        score *= min(n_words, 10) / 10.0                # tiêu đề thường >= 5-6 từ
        score *= 1.0 - 0.6 * (cl[0]["top"] / page_h)    # nằm càng cao càng tốt
        if score > bs:
            best, bs = cl, score
    return best


# ----------------------------------------------------------------- sửa lỗi OCR bằng từ vựng của trang
def _fix_with_vocab(text, vocab):
    out = []
    for w in text.split():
        core = re.sub(r"^\W+|\W+$", "", w)
        if len(core) >= 4 and core.isalpha() and core.lower() not in vocab:
            best, br = None, 0.0
            for v in vocab:
                if abs(len(v) - len(core)) > 1:
                    continue
                r = SequenceMatcher(None, core.lower(), v).ratio()
                if r > br:
                    best, br = v, r
            if best and br >= 0.85:
                fixed = best.capitalize() if core[:1].isupper() else best
                w = w.replace(core, fixed)
        out.append(w)
    return " ".join(out)


# ----------------------------------------------------------------- hàm chính
def parse_article(lines, gray):
    page_h = gray.shape[0]
    body_h = float(np.median([l["height"] for l in lines if l["n_words"] >= 5] or [25]))

    header = find_header(gray)
    url_text = find_url_text(gray)
    url = parse_url(url_text)
    source = detect_source(lines, header, url_text)
    if not source and url["domain"]:
        source = next((k for k, (d, _) in SOURCES.items() if d == url["domain"]), None)

    cands = _title_candidates(lines, page_h, body_h)
    title_lines, sim = (None, 0.0)
    if header:
        title_lines, sim = find_title_by_header(cands, header)
    method = "header"
    if not title_lines:
        title_lines = find_title_by_anchor(lines, gray, page_h, body_h)
        method = "anchor"
    if not title_lines:
        title_lines = find_title_heuristic(cands, gray, body_h)
        method = "heuristic"

    title, title_conf = "", 0.0
    if title_lines:
        box = (min(l["left"] for l in title_lines), min(l["top"] for l in title_lines),
               max(l["right"] for l in title_lines), max(l["bottom"] for l in title_lines))
        first_words = [w for l in title_lines for w in l["words"]]
        first = " ".join(w for w, _ in first_words)
        first_conf = float(np.mean([c for _, c in first_words])) if first_words else 0.0
        re_txt, re_conf, re_words = reread_box(gray, box)
        if first_words and re_words:
            title, title_conf = merge_readings(first_words, re_words)
        else:
            title, title_conf = first, first_conf
    if header and (not title or title_conf < 65):
        title, title_conf, method = header, 60.0, "header-only"

    # từ vựng đáng tin: từ conf cao ở thân bài (ngoài các dòng tiêu đề)
    title_ids = {id(l) for l in (title_lines or [])}
    vocab = set()
    for l in lines:
        if id(l) in title_ids:
            continue
        for w, c in l["words"]:
            core = re.sub(r"^\W+|\W+$", "", w).lower()
            if c >= 88 and len(core) >= 3 and core.isalpha():
                vocab.add(core)
    title = re.split(r"\s*[|¦]\s*", title)[0].strip()
    title = _fix_with_vocab(title, vocab)
    header = _fix_with_vocab(header, vocab) if header else header

    # chú thích ảnh "(Ảnh: ...)" không phải tiêu đề
    if re.search(r"\(\s*[ảẢaA]nh\s*:", title):
        title, title_conf = "", 0.0
        title_lines = None

    # thân bài: các dòng đủ dài, conf tốt, nằm dưới tiêu đề
    t_bottom = max((l["bottom"] for l in (title_lines or [])), default=0)
    body_lines = [l for l in lines
                  if l["top"] > t_bottom and l["n_words"] >= 4 and l["conf"] >= 60
                  and l["top"] < 0.96 * page_h and not AUTHOR_RE.match(l["text"])
                  and not re.search(r"https?|\.htm", l["text"], re.I)]

    return {
        "title": title.strip(),
        "title_conf": round(title_conf, 1),
        "title_method": method,
        "header": header,
        "header_title_similarity": round(sim, 2),
        "source": source,
        "source_domain": SOURCES[source][0] if source else None,
        "url_text": url_text,
        "url": url,
        "date": find_date(lines),
        "body": "\n".join(l["text"] for l in body_lines),
    }
