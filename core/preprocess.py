"""
Tiền xử lý ảnh chụp trang báo in:
  1. Tìm tờ giấy trong ảnh (bỏ nền caro, bóng đổ) và nắn phẳng (perspective warp)
  2. Chuẩn hóa ánh sáng (xóa bóng đổ) + làm mượt nhẹ để chữ rõ nét
Việc xoay (0/90/180/270) và lật gương được xử lý ở ocr_engine.py
vì cần chạy thử OCR để biết hướng nào đúng.
"""
import cv2
import numpy as np

TARGET_LONG_SIDE = 2400  # chiều dài cạnh dài của trang sau khi phóng to (px)


def _order_points(pts):
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")


def find_page(img_bgr):
    """Trả về 4 đỉnh (tl,tr,br,bl) của tờ giấy hoặc None nếu không tìm thấy."""
    h, w = img_bgr.shape[:2]
    scale = 800.0 / max(h, w)
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    # Giấy: ít màu (độ bão hòa thấp) và sáng. Nền xanh/caro có độ bão hòa cao.
    low_sat = sat < 70
    if low_sat.sum() > 100:
        # Otsu trên độ sáng của các điểm ít màu: tách giấy (sáng) khỏi sọc trắng/bóng tối của nền
        vv = val[low_sat].reshape(-1, 1)
        v_thr, _ = cv2.threshold(vv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        v_thr = max(80.0, float(v_thr))
    else:
        v_thr = 120.0
    th = (low_sat & (val > v_thr)).astype(np.uint8) * 255
    # Sọc trắng mảnh của tấm caro bị loại bởi phép mở; chữ/ảnh trong trang được lấp bởi phép đóng
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41)))

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 0.15 * small.shape[0] * small.shape[1]:
        return None

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.02, 0.03, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        # chỉ nhận tứ giác bao khít vùng giấy (tránh tứ giác méo / tam giác)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.93 * hull_area:
            quad = approx.reshape(4, 2)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return _order_points(quad / scale)


def warp_page(img_bgr, quad):
    """Nắn tờ giấy thành hình chữ nhật đứng (cạnh dài = chiều cao)."""
    tl, tr, br, bl = quad
    w = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    h = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    if w > h:  # giấy nằm ngang trong ảnh -> quay sao cho cạnh dài thành chiều cao
        quad = np.array([bl, tl, tr, br], dtype="float32")
        w, h = h, w
    out_h = TARGET_LONG_SIDE
    out_w = int(round(out_h * w / h))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img_bgr, M, (out_w, out_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def enhance(gray):
    """Làm rõ chữ: chia cho nền sáng (xóa bóng đổ / sáng không đều) rồi làm mượt nhẹ.
    (Đã thử nghiệm: cách này cho nhiều từ nhận đúng nhất, hơn nhị phân hóa/khử nhiễu mạnh.)"""
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), 51)
    norm = cv2.divide(gray, bg, scale=255)
    return cv2.bilateralFilter(norm, 5, 25, 5)


def preprocess(img_bgr):
    """
    Trả về dict:
      page_gray : ảnh xám đã nắn phẳng + chuẩn hóa sáng (dùng cho OCR)
      found_page: có tìm thấy tờ giấy hay không
      page_color: ảnh màu đã nắn phẳng (để hiển thị)
    """
    quad = find_page(img_bgr)
    if quad is not None:
        page = warp_page(img_bgr, quad)
        found = True
    else:
        h, w = img_bgr.shape[:2]
        s = TARGET_LONG_SIDE / max(h, w)
        page = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        found = False
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    return {"page_gray": enhance(gray), "page_color": page, "found_page": found}


def rotate(img, k):
    """Xoay ngược chiều kim đồng hồ k*90 độ."""
    return np.ascontiguousarray(np.rot90(img, k))
