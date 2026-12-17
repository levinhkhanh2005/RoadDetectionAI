# RoadDetectionAI

Ứng dụng phát hiện, theo dõi và đếm phương tiện đường bộ từ ảnh, video hoặc camera. Dự án dùng YOLO (Ultralytics), ByteTrack, OpenCV, Streamlit và PostgreSQL.

## Tính năng

- Nhận diện xe đạp, ô tô, xe máy, xe buýt và xe tải.
- Theo dõi ID và đếm xe khi cắt qua vạch ảo; hỗ trợ vùng ROI.
- Chạy qua CLI/OpenCV hoặc giao diện web Streamlit.
- Lưu kết quả cục bộ dạng CSV; tùy chọn lưu phiên và sự kiện vào PostgreSQL.
- Huấn luyện và đánh giá model bằng các script trong thư mục gốc.

> Ước lượng tốc độ phụ thuộc hiệu chuẩn camera và giả định phối cảnh. Không dùng kết quả làm thiết bị đo tốc độ đã được chứng nhận.

## Yêu cầu

- Python 3.10 trở lên.
- Windows, Linux hoặc macOS; webcam chỉ dùng được khi hệ điều hành và OpenCV truy cập được thiết bị.
- CPU để chạy cơ bản; CUDA tùy chọn. Cài PyTorch phù hợp với hệ điều hành/CUDA trước nếu cần GPU.
- PostgreSQL chỉ bắt buộc khi dùng lịch sử, người dùng hoặc sự kiện lưu trong cơ sở dữ liệu.

## Cài đặt

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Trên Linux/macOS, tạo môi trường bằng `python3 -m venv .venv` và kích hoạt qua `source .venv/bin/activate`.

Model mặc định được đặt tại `models/yolov8n.pt`; Ultralytics có thể tải model nền khi chạy lần đầu. Có thể truyền model khác bằng `--model` cho CLI. Dữ liệu mẫu và dataset huấn luyện không được đóng gói trong repository; đặt chúng tại đường dẫn được truyền cho chương trình hoặc cấu hình trong script huấn luyện. Chỉ dùng dữ liệu/model mà bạn có quyền sử dụng.

## Chạy ứng dụng

Giao diện web:

```powershell
streamlit run app_streamlit.py
```

CLI với camera, video hoặc ảnh:

```powershell
python main.py --source 0
python main.py --source data/samples/traffic.mp4 --save
python main.py --source data/samples/traffic.jpg --save
```

Các tùy chọn hữu ích: `--model PATH`, `--conf 0.35`, `--line-y 0.65`, `--device cpu|cuda`, `--no-show`. Thêm cả `--camera-id ID --location-id ID` để ghi phiên và sự kiện vào PostgreSQL. Khi thiếu hai ID này, chế độ CLI vẫn có thể xuất CSV cục bộ.

Kết quả được ghi vào `data/output/`. Phím điều khiển cửa sổ OpenCV: `q`/`Esc` thoát, `p` tạm dừng, `h` bật/tắt heatmap, `s` chụp ảnh và `r` đặt lại bộ đếm.

## PostgreSQL và migration

1. Tạo database và user PostgreSQL riêng cho ứng dụng.
2. Sao chép cấu hình mẫu rồi thay bằng thông tin riêng:

   ```powershell
   Copy-Item .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```

3. Đặt `database_url`, `local_admin_username` và `local_admin_password` trong `.streamlit/secrets.toml`. Dùng mật khẩu mạnh, không commit file secrets. Có thể dùng biến môi trường `DATABASE_URL` thay cho `database_url`.
4. Chạy migration và mở ứng dụng:

   ```powershell
   python -m alembic upgrade head
   streamlit run app_streamlit.py
   ```

Tạo backup PostgreSQL bằng `scripts/backup_postgres.ps1` (cần `pg_dump` trong PATH). Lưu backup ở nơi an toàn và kiểm tra quy trình khôi phục trước khi vận hành thật. Sau khi cập nhật code có migration mới, chạy `python -m alembic upgrade head`.

## Huấn luyện và đánh giá

Các tiện ích `train.py`, `evaluate.py` và `compare_runs.py` làm việc với cấu hình dataset YOLO và các thư mục run được chỉ định trong tham số của script. Dataset cần có quyền truy cập, cấu trúc YOLO hợp lệ và file YAML cấu hình. Kết quả huấn luyện có thể lớn; nên lưu bên ngoài Git hoặc dùng kho artifact phù hợp.

Benchmark đã lưu trong `runs/detect/` là kết quả của các lần chạy cụ thể, không phải cam kết hiệu năng chung. Để so sánh công bằng, hãy ghi rõ dataset/split, model, cấu hình, thiết bị, phiên bản thư viện và thời gian đo; không so trực tiếp FPS nếu phần cứng hoặc cách đo khác nhau.

## Kiểm tra chất lượng

```powershell
python -m unittest discover -s tests -v
python test_system.py
```

Kiểm thử đơn vị không cần GPU. Smoke test hệ thống có thể cần model, nguồn video/ảnh và cấu hình phù hợp. GitHub Actions tự chạy unit tests khi push hoặc pull request.

## Cấu trúc chính

```text
app_streamlit.py       Dashboard web
main.py                CLI/OpenCV
src/                   Detector, tracker, xử lý ảnh/video, database
tests/                 Unit tests
migrations/            Alembic database migrations
scripts/               Công cụ backup
models/                Model weights (không bắt buộc commit)
data/output/           Kết quả chạy cục bộ (không commit)
```

## Bảo mật và quyền riêng tư

Không đưa secrets, dữ liệu camera hoặc video có thông tin cá nhân vào Git. Hạn chế quyền truy cập database theo nguyên tắc cần thiết, bảo vệ backup và xác định thời hạn lưu/xóa dữ liệu trước khi triển khai.

## Giấy phép

Chưa có file giấy phép ở repository này. Hãy xác định giấy phép cho mã nguồn và kiểm tra riêng điều khoản của model, dataset và các thư viện trước khi phân phối.
