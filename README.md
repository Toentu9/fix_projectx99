# OCR báo thể thao

Ảnh chụp trang báo in (Dân trí, Tuổi Trẻ, ...) → **văn bản** → **từ khóa chính** → **link bài báo gốc**.

## Cách hoạt động

| Bước | File | Việc làm |
|---|---|---|
| 1. Chỉnh ảnh | `core/preprocess.py` | Tìm tờ giấy, bỏ nền caro, nắn phẳng, xóa bóng đổ |
| 2. OCR | `core/ocr_engine.py` | Chỉnh nghiêng, tự thử xoay 0/90/180/270 và **lật gương**, chọn hướng cho kết quả tốt nhất, OCR bằng Tesseract (vie+eng) |
| 3. Hiểu bài báo | `core/article.py` | Tìm tiêu đề thật (đối chiếu dòng header nhỏ, dòng "Tác giả", cỡ chữ/độ đậm), tên báo, ngày, URL in ở chân trang |
| 4. Từ khóa | `core/keywords.py` | Tên riêng (người/đội/giải), thuật ngữ thể thao, cụm từ ở tiêu đề lặp lại trong bài; chấm điểm theo vị trí + tần suất |
| 5. Tìm link | `core/search.py` | Tìm web bằng tiêu đề, chấm điểm theo độ giống tiêu đề + từ khóa + tên miền + ID bài; mở thử link để so nội dung |
| Web | `app.py`, `templates/index.html` | Giao diện upload ảnh và hiển thị kết quả |

## Cài đặt

1. Cài **Python 3.10+**.
2. Cài **Tesseract OCR** (bản 5.x) **và chọn gói ngôn ngữ Vietnamese**:
   - Windows: https://github.com/UB-Mannheim/tesseract/wiki (khi cài, tick "Vietnamese" trong Additional language data).
   - Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-vie`
   - macOS: `brew install tesseract tesseract-lang`
3. Cài thư viện: `pip install -r requirements.txt`
4. Chạy: `python app.py` rồi mở http://127.0.0.1:5000

Nếu Windows báo không tìm thấy Tesseract: đặt biến môi trường `TESSERACT_CMD`
(ví dụ `C:\Program Files\Tesseract-OCR\tesseract.exe`).

## Tăng độ chính xác tiếng Việt (khuyến nghị)

Gói `vie` đi kèm thường là bản "fast" nên hay sai dấu. Tải `vie.traineddata` bản **best** tại
https://github.com/tesseract-ocr/tessdata_best và đặt vào thư mục `tessdata/` của dự án
(tạo thư mục nếu chưa có). Ứng dụng tự dùng file này; bạn cũng cần `eng.traineddata` bản best trong cùng thư mục.

## Tìm link bài báo

- Cần Internet. Mặc định dùng thư viện `ddgs` (DuckDuckGo), dự phòng DuckDuckGo HTML.
- Muốn ổn định hơn: tạo Google Programmable Search và đặt biến môi trường `GOOGLE_API_KEY`, `GOOGLE_CSE_ID`.
- Mỗi kết quả có điểm (0-1) và nhãn tin cậy. Ô "Mở thử link để kiểm chứng" sẽ tải trang và so tiêu đề + nội dung với văn bản OCR; link nào khớp cao mới được xếp đầu.
- Nếu bài quá cũ hoặc không được search engine lập chỉ mục thì có thể không tìm ra; khi đó nhãn sẽ là "Thấp - cần kiểm tra".

## Lưu ý

- Mỗi ảnh mất khoảng 5-15 giây để OCR (tùy máy).
- Ảnh nên thấy rõ tiêu đề; ảnh bị cắt mất phần đầu trang sẽ cho tiêu đề kém chính xác hơn.
- Đã thử trên 37 ảnh mẫu (Dân trí, Tuổi Trẻ; ảnh xoay, lật gương, nghiêng, nền caro).
