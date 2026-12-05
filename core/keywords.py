"""
Chọn từ khóa liên quan nhất tới nội dung bài báo thể thao (tiếng Việt).

Không dùng thư viện NLP nặng. Cách làm:
  1. Tìm "thực thể" = cụm từ viết hoa liên tiếp (Cristiano Ronaldo, Al Nassr, Kento Momota,
     ASEAN Para Games, AVC Cup 2026 ...) + khớp từ điển thuật ngữ/giải đấu thể thao.
  2. Thêm các cụm 2-3 âm tiết trong tiêu đề nếu chúng lặp lại trong thân bài (bơi lội, thi đấu...).
  3. Chấm điểm: xuất hiện ở tiêu đề / header >> tần suất ở thân bài; thực thể dài, từ khóa
     thể thao đặc thù được cộng điểm; loại từ dừng và từ OCR kém.
  4. Loại cụm bị bao trong cụm dài hơn (vd. 'Ronaldo' khi đã có 'Cristiano Ronaldo Jr').
"""
import math
import re
from collections import Counter, defaultdict

from .article import strip_accents, norm_key

# ----------------------------------------------------------------- từ dừng (mức âm tiết)
_STOP_RAW = """
và của là có trong được cho với các những một này đã khi từ ở tại về như để không nhưng nên vì nếu sau
trước đó người rất cũng đang sẽ bị theo đến ra lên xuống còn nhiều hơn thì mà hay hoặc nó họ ông bà anh chị
em tôi chúng ta mình ấy kia nào đâu gì sao bao nhiêu mỗi mọi cả tất vẫn vừa mới lại luôn càng chỉ đều
phải thể thế vậy nên bởi do vào qua cùng giữa trên dưới ngoài thêm nữa đây đấy rồi cũng chưa từng
hơn kém gần xa lúc ngày tháng năm giờ phút giây nay hôm qua mai trở nên làm cần muốn biết thấy nói
cho biết lên tới tiếp tục theo như đồng thời tuy nhiên tuy dù mặc dầu vì vậy do đó nhờ giúp
the of and in to a for on at by
dân trí tuổi trẻ tác giả ảnh htm https http com vn print trang
""".split()
STOP = set(strip_accents(w) for w in _STOP_RAW)
STOP_ACC = set(_STOP_RAW)

# ----------------------------------------------------------------- từ điển thể thao
# (cụm, trọng số). Giải đấu / sự kiện đặc thù nặng điểm hơn từ chung chung.
SPORT_TERMS = {
    # môn thể thao
    "bóng đá": 1.6, "bóng chuyền": 1.8, "cầu lông": 1.8, "bơi lội": 1.8, "quần vợt": 1.8,
    "bóng rổ": 1.8, "bóng bàn": 1.8, "điền kinh": 1.8, "cờ vua": 1.8, "billiards": 1.8, "pool": 1.2,
    "võ thuật": 1.5, "karate": 1.5, "taekwondo": 1.5, "judo": 1.5, "boxing": 1.5, "mma": 1.5,
    "thể dục dụng cụ": 1.6, "cử tạ": 1.6, "bắn súng": 1.6, "đua xe": 1.5, "golf": 1.6,
    "futsal": 1.6, "pickleball": 1.6, "esports": 1.4, "đá cầu": 1.4, "bóng ném": 1.4,
    # giải đấu / sự kiện
    "sea games": 2.6, "asiad": 2.6, "olympic": 2.6, "paralympic": 2.6, "para games": 2.6,
    "asean para games": 2.8, "world cup": 2.6, "euro": 2.0, "copa america": 2.4,
    "champions league": 2.6, "europa league": 2.4, "premier league": 2.6, "la liga": 2.6,
    "serie a": 2.6, "bundesliga": 2.6, "ligue 1": 2.6, "v-league": 2.6, "v league": 2.6,
    "nations league": 2.4, "uefa nations league": 2.6, "afc champions league": 2.6,
    "avc cup": 2.8, "world tour finals": 2.8, "world tour": 1.8, "grand slam": 2.6,
    "wimbledon": 2.6, "roland garros": 2.6, "us open": 2.4, "australian open": 2.4,
    "premier league pool": 2.6, "vòng loại": 1.2, "bán kết": 1.2, "chung kết": 1.2, "tứ kết": 1.2,
    "đại hội thể thao": 2.2, "giải vô địch": 1.8, "cúp quốc gia": 1.8,
    # thành tích / vai trò
    "huy chương vàng": 2.0, "huy chương bạc": 2.0, "huy chương đồng": 2.0, "hcv": 2.0, "hcb": 1.8,
    "hcđ": 1.8, "vô địch": 1.6, "kỷ lục": 1.6, "hạng ba": 1.4, "á quân": 1.6,
    "huấn luyện viên": 0.9, "hlv": 0.9, "đội tuyển": 1.0, "hợp đồng": 1.0, "chuyển nhượng": 1.4,
    "án phạt": 1.2, "cấm thi đấu": 1.4, "thi đấu": 0.8, "trận đấu": 0.7, "giành": 0.0,
}
SPORT_KEYS = {" ".join(norm_key(k)): w for k, w in SPORT_TERMS.items()}

NOISE_KEYS = {"google", "news", "googe", "gooale", "online", "date", "facebook", "zalo", "email"}

TOKEN_RE = re.compile(r"\w+(?:[-.’']\w+)*", re.UNICODE)
SENT_END = ".!?:;"


# ----------------------------------------------------------------- token hoá
def tokenize(text):
    """[(token, đứng_đầu_câu, có_dấu_câu_trước)]"""
    out = []
    prev_end = 0
    for m in TOKEN_RE.finditer(text):
        gap = text[prev_end:m.start()]
        before = gap.rstrip()
        last = before[-1:]
        at_start = (not out) or (last != "" and (last in SENT_END or last in "\"“”(["))
        # gap_punct: giữa token này và token trước có dấu câu (phẩy, chấm, ngoặc, gạch...) -> ngắt cụm
        out.append((m.group(0), at_start, bool(gap.strip())))
        prev_end = m.end()
    return out


def _is_cap(tok):
    return tok[:1].isupper() and not tok.isdigit()


def _is_year(tok):
    return bool(re.fullmatch(r"(19|20)\d{2}", tok))


def _is_stop(tok):
    # so khớp CÓ dấu để 'Ánh' (tên riêng) không bị nhầm với 'anh' (đại từ)
    return tok.lower() in STOP_ACC


def entity_spans(toks):
    """Các cụm viết hoa liên tiếp theo chỉ số token: [(i, j, đơn_đầu_câu)] (không vượt dấu câu/ranh giới câu)."""
    spans, i = [], 0
    while i < len(toks):
        tok, start, _ = toks[i]
        if _is_cap(tok) and not (start and _is_stop(tok)):
            j = i + 1
            while j < len(toks):
                t2, st2, punct2 = toks[j]
                if punct2 or st2:
                    break
                if (_is_cap(t2) and not _is_stop(t2)) or _is_year(t2):  # 'AVC Cup 2026'
                    j += 1
                else:
                    break
            spans.append((i, j, j - i == 1 and start))
            i = j
        else:
            i += 1
    return spans


def extract_entities(text, cap_mid=None):
    """Counter[surface] các thực thể viết hoa trong text."""
    toks = tokenize(text)
    c = Counter()
    for i, j, single_start in entity_spans(toks):
        phrase = " ".join(t for t, _, _ in toks[i:j])
        k = " ".join(norm_key(phrase))
        if single_start and cap_mid is not None and k not in cap_mid and not phrase.isupper():
            continue  # từ đầu câu viết hoa chỉ vì đầu câu
        if len(k) >= 2:
            c[phrase] += 1
    return c


def _count(hay_key, phrase_key):
    if not phrase_key:
        return 0
    return len(re.findall(r"(?= %s )" % re.escape(phrase_key), hay_key))


# ----------------------------------------------------------------- hàm chính
def extract_keywords(title, header="", body="", top_k=8):
    title = title or ""
    header = header or ""
    body = body or ""
    full = " ".join([title, header, body])

    title_key = " " + " ".join(norm_key(title)) + " "
    header_key = " " + " ".join(norm_key(header)) + " "
    body_key = " " + " ".join(norm_key(body)) + " "
    all_key = title_key + header_key + body_key

    # từ viết hoa ở giữa câu (để phân biệt với từ viết hoa vì đầu câu)
    cap_mid = set()
    for text in (title, body):      # header OCR nhiễu nên không dùng
        for tok, start, _ in tokenize(text):
            if _is_cap(tok) and not start:
                cap_mid.add(" ".join(norm_key(tok)))

    cands = {}  # key -> dict

    def add(phrase, kind, bonus):
        k = " ".join(norm_key(phrase))
        if not k:
            return
        d = cands.setdefault(k, {"surfaces": Counter(), "kind": kind, "bonus": 0.0})
        d["surfaces"][phrase] += 1
        d["bonus"] = max(d["bonus"], bonus)
        if kind == "sport":
            d["kind"] = "sport"

    # 1) thực thể viết hoa
    ent_counter = Counter()
    for text in (title, body):      # header OCR nhiễu: không dùng để sinh thực thể
        ent_counter.update(extract_entities(text, cap_mid))
    for phrase, n in ent_counter.items():
        ntok = len(phrase.split())
        add(phrase, "entity", 1.0 + 0.9 * min(ntok - 1, 2))

    # 2) từ điển thể thao
    for k, w in SPORT_KEYS.items():
        if w > 0 and _count(all_key, k) > 0:
            # lấy bề mặt gốc từ title/body nếu có, mặc định dùng key
            surf = k
            m = re.search(r"\b" + r"\W+".join(map(re.escape, k.split())) + r"\b",
                          strip_accents(full), re.I)
            if m:
                surf = full[m.start():m.end()]
            add(surf, "sport", w)

    # 3) n-gram trong tiêu đề (2-3 âm tiết) lặp lại ở thân bài
    ttoks = tokenize(title)
    tspans = entity_spans(ttoks)
    for n in (5, 4, 3, 2):
        for i in range(len(ttoks) - n + 1):
            win = ttoks[i:i + n]
            if any(w[2] for w in win[1:]):          # không vượt qua dấu câu
                continue
            j = i + n
            # không cắt ngang / nằm lọt trong một thực thể (thực thể đã được thêm riêng)
            if any((i < b and j > a) and not (i <= a and j >= b) for a, b, _ in tspans):
                continue
            ws = [w[0] for w in win]
            if _is_stop(ws[0]) or _is_stop(ws[-1]) or any(w.isdigit() or len(w) < 2 for w in ws):
                continue
            k = " ".join(norm_key(" ".join(ws)))
            if _count(body_key, k) >= (1 if n >= 4 else 2):
                add(" ".join(ws), "phrase", 0.6 + 0.2 * n)

    # 4) từ đơn nội dung xuất hiện nhiều ở thân bài
    word_counts = Counter(norm_key(body))
    surf_map = defaultdict(Counter)
    for tok, _, _ in tokenize(body):
        surf_map[" ".join(norm_key(tok))][tok] += 1
    for k, n in word_counts.items():
        if n >= 4 and len(k) >= 5 and not k.isdigit():
            surf = surf_map[k].most_common(1)[0][0]
            if not _is_stop(surf):
                add(surf, "word", 0.3)

    # ----- chấm điểm
    scored = []
    for k, d in cands.items():
        toks = k.split()
        surface0 = d["surfaces"].most_common(1)[0][0].strip()
        stoks = surface0.split()
        if all(_is_stop(t) for t in stoks):
            continue
        if (_is_stop(stoks[0]) or _is_stop(stoks[-1])) and d["kind"] != "sport":
            continue
        if all(t.isdigit() for t in toks):
            continue
        if any(t in NOISE_KEYS for t in toks):      # chữ giao diện trang web (Google News...)
            continue
        tf_body = _count(body_key, k)
        in_title = _count(title_key, k) > 0 and d["kind"] != "word"
        in_header = _count(header_key, k) > 0 and d["kind"] != "word"
        # tiêu đề đã chứa phần lớn từ -> tính cả khớp một phần với cụm dài
        score = (4.0 if in_title else 0.0) + (1.5 if in_header else 0.0)
        score += 1.3 * math.log1p(tf_body)
        score += d["bonus"]
        if d["kind"] == "entity" and len(toks) == 1 and len(toks[0]) <= 2:
            score -= 1.5
        if d["kind"] == "word" and not in_title:
            score -= 0.4
        surface = d["surfaces"].most_common(1)[0][0].strip()
        scored.append({"keyword": surface, "key": k, "score": round(score, 2),
                       "kind": d["kind"], "in_title": in_title, "freq": tf_body})

    scored.sort(key=lambda x: (-x["score"], -len(x["key"])))

    # ----- loại cụm bị bao trong cụm tốt hơn
    picked = []
    for c in scored:
        ck = " " + c["key"] + " "
        dup = False
        for p in picked:
            pk = " " + p["key"] + " "
            if ck in pk:                                   # c nằm trong p (p dài hơn)
                if not (c["freq"] >= 2 * max(p["freq"], 1) and c["kind"] != "word" and c["freq"] >= 3):
                    dup = True
                    break
            elif pk in ck and c["score"] >= p["score"] - 1.0:   # p nằm trong c: c thay p
                picked.remove(p)
                break
        if not dup:
            picked.append(c)
        if len(picked) >= top_k + 4:
            break
    picked.sort(key=lambda x: -x["score"])
    final = picked[:top_k]

    # ----- câu truy vấn tìm kiếm: ưu tiên tiêu đề; nếu không có thì ghép từ khóa
    if title.strip():
        query = title.strip()
    else:
        query = " ".join(k["keyword"] for k in final[:4])
    entities = [k["keyword"] for k in final if k["kind"] in ("entity",)][:3]
    return {"keywords": final, "query": query, "entities": entities}
