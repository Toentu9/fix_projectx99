"""
Tìm link bài báo gốc khớp nhất với nội dung ảnh.

Nguồn bằng chứng (từ mạnh tới yếu):
  1. URL/ID in ngay trên trang báo (chân trang) -> dựng link in + link gốc, rồi kiểm chứng
  2. Tìm kiếm web bằng tiêu đề (ưu tiên đúng tên miền báo), rồi chấm điểm kết quả:
       độ giống tiêu đề + độ phủ từ khóa + tên miền + ID giống ID trên trang
  3. Mở thử các link điểm cao nhất, so tiêu đề thật + nội dung trang với văn bản OCR
     (đây là bước làm cho kết quả "đúng nhất" thay vì chỉ "gần giống")

Backend tìm kiếm (tự chọn theo thứ tự): Google Programmable Search (nếu có GOOGLE_API_KEY +
GOOGLE_CSE_ID) -> thư viện `ddgs` -> DuckDuckGo HTML. Cần có Internet.
"""
import os
import re
import html
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from urllib.parse import urlparse, parse_qs, unquote

import requests

from .article import SOURCES, norm_key, token_sim, strip_accents

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.5"}
TIMEOUT = 6                       # giây cho mỗi lần gọi mạng
SEARCH_BUDGET = float(os.getenv("SEARCH_BUDGET", "20"))   # tổng giây tối đa cho giai đoạn tìm kiếm

NEWS_DOMAINS = [
    "dantri.com.vn", "tuoitre.vn", "vnexpress.net", "thanhnien.vn", "vietnamnet.vn",
    "znews.vn", "laodong.vn", "bongdaplus.vn", "nhandan.vn", "baomoi.com", "tienphong.vn",
    "vov.vn", "vtv.vn", "thethao247.vn", "bongda.com.vn", "24h.com.vn", "soha.vn",
    "kenh14.vn", "nld.com.vn", "baophapluat.vn", "sggp.org.vn", "plo.vn", "cafef.vn",
]


# mạng xã hội / video / từ điển: không phải bài báo gốc
BLOCKED_DOMAINS = ("facebook.com", "fb.com", "fb.watch", "youtube.com", "youtu.be", "tiktok.com",
                   "instagram.com", "twitter.com", "x.com", "threads.net", "threads.com", "pinterest.com",
                   "reddit.com", "wikipedia.org", "zalo.me")
NEWS_DOMAINS += ["vtcnews.vn", "vietnamplus.vn", "qdnd.vn", "congan.com.vn", "baovanhoa.vn"]


def _is_blocked(url):
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS)


# ----------------------------------------------------------------- tiện ích
def _digits_distance(a, b):
    """Khoảng cách chỉnh sửa (Levenshtein) giữa 2 chuỗi số."""
    if not a or not b:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _clean_result_title(t):
    t = html.unescape(t or "").strip()
    # bỏ hậu tố tên báo: "... - Báo Dân trí", "... | Tuổi Trẻ Online"
    t = re.split(r"\s+[-–|]\s+(?=[^-–|]{0,40}$)", t)[0]
    return t.strip()


def _url_id(url):
    m = re.search(r"(\d{14,19})(?:\.[a-z]+)?/?$", url.split("?")[0])
    return m.group(1) if m else ""


def _looks_like_article(url):
    path = urlparse(url).path
    if path in ("", "/"):
        return False
    if re.search(r"/(tag|tags|topic|chu-de|tim-kiem|search)/", path) or re.search(r"-tag\d+|/tag/", path):
        return False
    return bool(re.search(r"\.(htm|html|chn|epi|ldo|vnp)$", path) or re.search(r"\d{6,}", path))


def _domain(url):
    return urlparse(url).netloc.lower().replace("www.", "")


# ----------------------------------------------------------------- backend tìm kiếm
def _search_google_cse(q, n=10):
    key, cx = os.getenv("GOOGLE_API_KEY"), os.getenv("GOOGLE_CSE_ID")
    if not (key and cx):
        return None
    r = requests.get("https://www.googleapis.com/customsearch/v1",
                     params={"key": key, "cx": cx, "q": q, "num": min(n, 10), "hl": "vi", "gl": "vn"},
                     timeout=TIMEOUT)
    r.raise_for_status()
    return [{"url": it["link"], "title": it.get("title", ""), "snippet": it.get("snippet", "")}
            for it in r.json().get("items", [])]


def _is_relevant(query, results):
    """Có ít nhất 1 kết quả chứa từ 3 từ của truy vấn trở lên (loại kết quả rác kiểu từ điển)."""
    words = set(norm_key(re.sub(r"site:\S+", " ", query)))
    need = min(3, len(words))
    return any(len(words & set(norm_key(f"{r['title']} {r['snippet']}"))) >= need for r in results)


def _search_serper(q, n=10):
    """Kết quả Google qua Serper.dev (cần biến môi trường SERPER_API_KEY)."""
    key = os.getenv("SERPER_API_KEY")
    if not key:
        return None
    r = requests.post("https://google.serper.dev/search",
                      json={"q": q.replace('"', ""), "gl": "vn", "hl": "vi"},
                      headers={"X-API-KEY": key}, timeout=TIMEOUT)
    r.raise_for_status()
    return [{"url": it["link"], "title": it.get("title", ""), "snippet": it.get("snippet", "")}
            for it in r.json().get("organic", [])[:n]]


def _search_tavily(q, n=10):
    """Tavily Search API (cần biến môi trường TAVILY_API_KEY)."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return None
    site = re.search(r"site:(\S+)", q)
    payload = {"query": re.sub(r"site:\S+", "", q).replace('"', "").strip(),
               "max_results": min(n, 20), "search_depth": "basic"}
    if site:
        payload["include_domains"] = [site.group(1)]
    r = requests.post("https://api.tavily.com/search", json=payload,
                      headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT)
    r.raise_for_status()
    return [{"url": it["url"], "title": it.get("title", ""), "snippet": it.get("content", "")}
            for it in r.json().get("results", [])]


DDGS_ENGINES = ("bing", "brave", "duckduckgo", "google", "yahoo", "mojeek", "yandex")


def _search_ddgs(q, n=10):
    """Thư viện ddgs: hỏi nhiều công cụ tìm kiếm cùng lúc rồi gộp kết quả
    (IP máy chủ đám mây hay bị một số công cụ từ chối)."""
    try:
        from ddgs import DDGS
    except ImportError:
        return None

    def one(engine):
        res = DDGS(timeout=6).text(q, region="vn-vi", max_results=n, backend=engine)
        out = [{"url": x.get("href") or x.get("url"), "title": x.get("title", ""),
                "snippet": x.get("body", "")} for x in (res or []) if (x.get("href") or x.get("url"))]
        return out if _is_relevant(q, out) else []

    merged, errors = {}, []
    with ThreadPoolExecutor(max_workers=len(DDGS_ENGINES)) as ex:
        for fut in [ex.submit(one, e) for e in DDGS_ENGINES]:
            try:
                for r in fut.result():
                    merged.setdefault(r["url"], r)
            except Exception as e:
                errors.append(e)
    if not merged and errors:
        raise errors[-1]
    return list(merged.values())


def _search_ddg_html(q, n=10):
    r = requests.post("https://html.duckduckgo.com/html/", data={"q": q, "kl": "vn-vi"},
                      headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    out = []
    for m in re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', r.text, re.S):
        href, title = m.group(1), re.sub(r"<[^>]+>", "", m.group(2))
        if "uddg=" in href:
            href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
        snip = ""
        tail = r.text[m.end():m.end() + 1500]
        sm = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', tail, re.S)
        if sm:
            snip = re.sub(r"<[^>]+>", "", sm.group(1))
        out.append({"url": href, "title": html.unescape(title), "snippet": html.unescape(snip)})
        if len(out) >= n:
            break
    return out


def _search_google_news(q, n=10):
    """Google News RSS: không cần API key. Link trả về là link chuyển hướng của Google News."""
    r = requests.get("https://news.google.com/rss/search",
                     params={"q": q.replace('"', ""), "hl": "vi", "gl": "VN", "ceid": "VN:vi"},
                     headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    out = []
    for it in ET.fromstring(r.content).iter("item"):
        src = it.find("source")
        item = {"url": it.findtext("link", ""), "title": it.findtext("title", ""), "snippet": "",
                "source_domain": _domain(src.get("url", "")) if src is not None else ""}
        if item["url"] and _is_relevant(q, [item]):
            out.append(item)
        if len(out) >= n:
            break
    return out


def web_search(query, n=10, log=None):
    """Hỏi tất cả các nguồn và gộp kết quả, trả về (list {url,title,snippet}, tên các nguồn)."""
    errors, merged, used = [], {}, []
    for name, fn in (("serper", _search_serper), ("tavily", _search_tavily), ("google_cse", _search_google_cse),
                     ("ddgs", _search_ddgs), ("google_news", _search_google_news), ("ddg_html", _search_ddg_html)):
        if name == "ddg_html" and merged:   # chỉ dùng làm dự phòng
            continue
        try:
            res = fn(query, n)
            if res:
                used.append(name)
                for r in res:
                    merged.setdefault(r["url"], r)
                if name == "serper":    # đã có kết quả Google: không cần chờ các nguồn miễn phí
                    break
        except Exception as e:  # mạng lỗi, bị chặn, hết hạn mức...
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:80]}")
    if log is not None:
        log.extend(e for e in errors if e not in log)
    return list(merged.values()), "+".join(used) or None


# ----------------------------------------------------------------- tải & kiểm chứng trang
def fetch_page(url):
    """Trả về {ok, title, text, final_url}. Không ném lỗi."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, allow_redirects=True)
        if r.status_code != 200 or "html" not in r.headers.get("content-type", "html"):
            return {"ok": False}
        r.encoding = r.encoding or "utf-8"
        doc = r.text
        title = ""
        m = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)', doc, re.I) \
            or re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:title', doc, re.I) \
            or re.search(r"<title[^>]*>(.*?)</title>", doc, re.S | re.I) \
            or re.search(r"<h1[^>]*>(.*?)</h1>", doc, re.S | re.I)
        if m:
            title = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
        canon = re.search(r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\']([^"\']+)', doc, re.I)
        body = re.sub(r"(?is)<(script|style|noscript|header|footer|nav)[^>]*>.*?</\1>", " ", doc)
        text = html.unescape(re.sub(r"<[^>]+>", " ", body))
        return {"ok": True, "title": _clean_result_title(title), "text": text[:60000],
                "final_url": r.url, "canonical": canon.group(1) if canon else ""}
    except Exception:
        return {"ok": False}


def _body_overlap(ocr_body, page_text):
    """Tỉ lệ từ đặc trưng (>=5 ký tự không dấu) của thân bài OCR có mặt trong trang web."""
    words = {w for w in norm_key(ocr_body) if len(w) >= 5 and not w.isdigit()}
    if len(words) < 5:
        return 0.0
    page = set(norm_key(page_text))
    hit = 0
    for w in words:
        if w in page:
            hit += 1
    return hit / len(words)


# ----------------------------------------------------------------- link dựng từ URL in trên trang
def candidates_from_page_url(url_info, source):
    """Từ domain/slug/ID OCR được ở chân trang, dựng các link khả dĩ."""
    out = []
    dom, ident, slug = url_info.get("domain"), url_info.get("id"), url_info.get("slug")
    if not dom or not ident:
        return out
    if dom == "dantri.com.vn" and 15 <= len(ident) <= 19:
        out.append({"url": f"https://dantri.com.vn/print-{ident}.htm", "why": "link bản in dựng từ ID in trên trang",
                    "id": ident})
    if dom == "tuoitre.vn":
        if slug:
            out.append({"url": f"https://tuoitre.vn/print/{slug}-{ident}.htm",
                        "why": "link bản in dựng từ URL in trên trang", "id": ident})
            canon_id = "20" + ident[3:] if ident.startswith("100") and len(ident) == 18 else ident
            out.append({"url": f"https://tuoitre.vn/{slug}-{canon_id}.htm",
                        "why": "link gốc dựng từ slug + ID in trên trang", "id": canon_id})
    elif slug:
        out.append({"url": f"https://{dom}/{slug}-{ident}.htm", "why": "dựng từ URL in trên trang", "id": ident})
    return out


# ----------------------------------------------------------------- hàm chính
def find_article_links(article, keywords, verify=True, max_verify=4, use_network=True):
    """
    article : dict từ core.article.parse_article
    keywords: dict từ core.keywords.extract_keywords
    Trả về {"best": {...}|None, "results": [...], "queries": [...], "backend": str, "notes": [...]}
    """
    notes, queries = [], []
    title = article.get("title", "")
    dom = article.get("source_domain")
    url_info = article.get("url", {}) or {}
    ocr_id = url_info.get("id") or ""
    kw_list = [k["keyword"] for k in keywords.get("keywords", [])]
    body = article.get("body", "")

    if not use_network:
        return {"best": None, "results": [], "queries": [], "backend": None,
                "notes": ["Tắt tìm kiếm mạng."]}

    # ---- 1. truy vấn
    ents = " ".join(keywords.get("entities", [])[:2])
    if title:
        if dom:
            queries.append(f'"{title}" site:{dom}')
        queries.append(f"{title} {dom.split('.')[0] if dom else ''}".strip())
    if ocr_id and dom == "dantri.com.vn":
        queries.append(f"dantri.com.vn {ocr_id}")
    if kw_list:
        queries.append(" ".join(kw_list[:4]) + (f" site:{dom}" if dom else ""))
    if ents and title:
        queries.append(f"{ents} {' '.join(norm_key(title)[:6])}")
    if kw_list:     # truy vấn ngắn, không giới hạn tên miền: dễ ra bài liên quan hơn
        queries.append(" ".join(kw_list[:3]))
    if ocr_id and dom:      # ID in trên trang: bằng chứng mạnh nhất
        queries.insert(0, f"{ocr_id} {dom}")
    if not title and body:  # ảnh không có tiêu đề: tìm bằng một câu trong thân bài
        line = max(body.splitlines()[:8], key=len)
        queries.insert(0, " ".join(line.split()[:14]))
    seen_q, uniq_q = set(), []
    for q in queries:
        if q not in seen_q:
            seen_q.add(q)
            uniq_q.append(q)
    queries = uniq_q[:5]

    # ---- 2. gom kết quả
    pool, backend = {}, None
    t_start = time.time()
    for q in queries:
        elapsed = time.time() - t_start
        # Hết ngân sách thời gian, hoặc đã có đủ kết quả sau 2 truy vấn -> dừng để trả lời nhanh
        if elapsed > SEARCH_BUDGET or (len(pool) >= 5 and len(pool) and queries.index(q) >= 2):
            if elapsed > SEARCH_BUDGET and not pool:
                notes.append("Dừng tìm kiếm sớm vì quá thời gian (công cụ tìm kiếm có thể đang chặn máy chủ).")
            break
        res, b = web_search(q, 10, notes)
        backend = backend or b
        for r in res:
            u = r["url"].split("#")[0]
            if _is_blocked(u):
                continue
            if u not in pool:
                pool[u] = {**r, "url": u, "queries": [q]}
            else:
                pool[u]["queries"].append(q)
    for c in candidates_from_page_url(url_info, article.get("source")):
        if c["url"] not in pool:
            pool[c["url"]] = {"url": c["url"], "title": "", "snippet": "", "queries": [], "from_page": c["why"],
                              "page_id": c["id"]}
    if not pool:
        notes.append("Không lấy được kết quả tìm kiếm (kiểm tra kết nối Internet / cài `ddgs`).")

    # ---- 3. chấm điểm sơ bộ
    scored = []
    for u, r in pool.items():
        rt = _clean_result_title(r.get("title", ""))
        t_sim = token_sim(title, rt) if (title and rt) else 0.0
        blob = f"{rt} {r.get('snippet', '')}"
        kw_cov = 0.0
        if kw_list:
            top = kw_list[:6]
            kw_cov = sum(1 for k in top if all(w in set(norm_key(blob)) for w in norm_key(k))) / len(top)
        d = r.get("source_domain") or _domain(u)
        d_bonus = 0.10 if dom and d.endswith(dom) else (0.03 if any(d.endswith(x) for x in NEWS_DOMAINS) else 0.0)
        rid = _url_id(u)
        id_bonus = 0.0
        if ocr_id and rid:
            dist = _digits_distance(ocr_id[-len(rid):] if len(ocr_id) > len(rid) else ocr_id, rid)
            id_bonus = 0.30 if dist <= 1 else 0.22 if dist <= 3 else 0.08 if ocr_id[:8] == rid[:8] else 0.0
        if r.get("from_page"):
            id_bonus = max(id_bonus, 0.15)
        penalty = 0.0 if r.get("source_domain") or _looks_like_article(u) else 0.25
        score = 0.60 * t_sim + 0.25 * kw_cov + d_bonus + id_bonus - penalty
        if not any(d == x or d.endswith("." + x) for x in NEWS_DOMAINS):
            score -= 0.15       # ưu tiên các trang báo
        scored.append({
            "url": u, "title": rt, "snippet": r.get("snippet", ""), "domain": d,
            "title_similarity": round(t_sim, 2), "keyword_coverage": round(kw_cov, 2),
            "id_bonus": round(id_bonus, 2), "score": round(min(max(score, 0.0), 1.0), 3),
            "from_page_url": r.get("from_page"), "verified": False,
        })
    scored.sort(key=lambda x: -x["score"])

    # ---- 4. kiểm chứng top-N bằng cách mở trang
    if verify and scored:
        # link Google News chỉ chuyển hướng bằng trình duyệt nên không mở kiểm chứng được
        checkable = [x for x in scored if _domain(x["url"]) != "news.google.com"]
        # luôn kiểm chứng link dựng từ URL in trên trang
        extra = [x for x in checkable[max_verify:] if x["from_page_url"]]
        for item in checkable[:max_verify] + extra:
            pg = fetch_page(item["url"])
            if not pg.get("ok"):
                item["fetch"] = "không mở được"
                continue
            p_sim = token_sim(title, pg["title"]) if title and pg["title"] else 0.0
            overlap = _body_overlap(body, pg["text"])
            v = 0.50 * p_sim + 0.40 * overlap + 0.10 * min(1.0, item["id_bonus"] / 0.30)
            item.update({
                "verified": True, "page_title": pg["title"], "page_title_similarity": round(p_sim, 2),
                "body_overlap": round(overlap, 2), "fetch": "ok",
                "canonical": pg.get("canonical") or pg.get("final_url"),
                "score": round(min(1.0, 0.30 * item["score"] + 0.70 * v), 3),
            })
            if item["title"] == "" and pg["title"]:
                item["title"] = pg["title"]
        scored.sort(key=lambda x: -x["score"])

    for it in scored:
        s = it["score"]
        it["confidence"] = ("Rất cao" if s >= 0.80 else "Cao" if s >= 0.60
                            else "Trung bình" if s >= 0.40 else "Thấp - cần kiểm tra")
    results = scored[:8]
    best = results[0] if results and results[0]["score"] >= 0.25 else None
    return {"best": best, "results": results, "queries": queries, "backend": backend, "notes": notes}
