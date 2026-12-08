# ToolResizeImage — Lọc dáng đứng, Phân loại Pose AI, Smart Crop & Batch Resize

Ứng dụng desktop viết bằng **Python + PySide6 (QSS)** giúp quét hàng nghìn ảnh từ thư mục bất kỳ, dùng AI (**MediaPipe Pose** hoặc **YOLOv8-Pose**) để lọc ảnh người đứng, phân loại hướng pose (`pose_trai`, `center`, `pose_phai` hoặc theo **Config ảnh mẫu tự định nghĩa**), căn khung **Smart Crop** không cắt mất đầu và resize chất lượng cao (**LANCZOS**).

---

## 1. Tính năng chính

- **Quét đệ quy thư mục nguồn**: Chọn `Input Folder` (hỗ trợ `.jpg`, `.jpeg`, `.png`, `.webp`) và `Output Folder`.
- **2 chế độ xuất ảnh**:
  - `Smart Crop theo người + Resize (LANCZOS)`: Tự động lấy trọng tâm theo bounding box người, chừa khoảng thở hợp lý phía trên đỉnh đầu và crop đúng tỉ lệ đích (mặc định `1200 × 1600`, tỉ lệ `3:4`).
  - `Chỉ lọc & copy giữ nguyên gốc`: Giữ nguyên file ảnh gốc, chỉ phân loại vào thư mục đích.
- **Lọc dáng đứng (Standing Filter)**: Kiểm tra trục cơ thể thẳng đứng (`vai → hông → gối → mắt cá`), kiểm tra góc khớp gối duỗi thẳng và tỉ lệ chiều cao cơ thể; tự động loại bỏ ảnh ngồi, nằm, ảnh phong cảnh hoặc ảnh chân dung cận mặt.
- **Phân loại hướng Pose & Config ảnh mẫu**:
  - **Tự động 3 hướng (`pose_trai`, `center`, `pose_phai`)**: Dựa trên yaw của đầu/vai/mũi với thanh trượt chỉnh ngưỡng nhạy (`Yaw Threshold`).
  - **Config & Ảnh mẫu (.json)**: Chủ động tạo thư mục/mục dáng đứng tùy ý, import ảnh mẫu cho từng mục (hoặc import cả cây thư mục mẫu), trích xuất vector đặc trưng chuẩn hóa COCO-17 độc lập với model và lưu thành file `.json` để tracking & nhận diện xuyên suốt cho các model AI về sau.
- **Đa luồng mượt mà**: Chạy bằng `QThread` + `ThreadPoolExecutor`, có thanh tiến trình, bộ đếm trực tiếp theo từng thư mục, xem trước skeleton + khung crop, log lỗi chi tiết và nút **Mở thư mục kết quả**.

---

## 2. Hướng dẫn cài đặt & chạy từng bước trên Windows

### Bước 1: Tạo môi trường ảo Python (khuyên dùng Python 3.11 hoặc 3.12)
Mở PowerShell hoặc Command Prompt tại thư mục `d:\ToolResizeImage`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(Nếu hệ thống có cả Python 3.12 và 3.13, nên ưu tiên Python 3.12 nếu muốn dùng MediaPipe ổn định: `C:\Users\ACER\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv`)*

### Bước 2: Cài đặt thư viện
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

> **Mẹo:** Nếu bạn chỉ dùng **YOLOv8-Pose**, có thể cài `PySide6 Pillow numpy opencv-python-headless ultralytics`. Lần đầu chạy YOLOv8-Pose, `ultralytics` sẽ tự tải `yolov8n-pose.pt` (~6 MB).

### Bước 3: Chạy ứng dụng
```powershell
python main.py
```

---

## 3. Hướng dẫn sử dụng nhanh

### Cách A: Lọc nhanh 3 hướng (`pose_trai`, `center`, `pose_phai`)
1. Ở tab **Xử lý hàng loạt**, chọn `Input Folder` và `Output Folder`.
2. Nhập kích thước đầu ra (mặc định `1200 × 1600`) và chọn chế độ **Smart Crop theo người + Resize**.
3. Chọn model AI (**MediaPipe Pose** hoặc **YOLOv8-Pose**) và bật **Lọc dáng đứng**.
4. Chọn **Tự động 3 hướng**, điều chỉnh thanh **Ngưỡng nhạy Yaw** (mặc định `0.18`).
5. Nhấn **Bắt đầu xử lý**. Sau khi xong, nhấn **Mở thư mục kết quả**.

### Cách B: Tạo Config từ ảnh mẫu & dùng cho các model sau
1. Chuyển sang tab **Config & Ảnh mẫu (Pose Profile)**.
2. Nhấn **+ Tạo mục** để tự tạo các tên thư mục dáng đứng mong muốn (hoặc nhấn **Import thư mục mẫu** nếu đã chia sẵn ảnh vào các thư mục con).
3. Chọn từng mục, nhấn **+ Import ảnh mẫu...** để AI trích xuất khung xương và vector đặc trưng.
4. Nhấn **Lưu Config** (lưu thành file `.json` trong thư mục `configs/`) rồi nhấn **Áp dụng Config này để chạy lọc**.
5. Khi chạy ở tab **Xử lý hàng loạt**, bạn có thể đổi qua lại giữa MediaPipe và YOLOv8-Pose mà vẫn dùng chung file Config `.json` đã lưu (hoặc nhấn **Trích xuất lại bằng Model hiện tại** bất kỳ lúc nào).

---

## 4. Chạy kiểm thử tự động (Unit Tests)
```powershell
python -m unittest discover -s tests -v
```
