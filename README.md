# Vietnam Stock Prediction

Dự án xây dựng pipeline thu thập, xử lý dữ liệu và thử nghiệm các mô hình dự đoán giá cổ phiếu Việt Nam.

## Cấu trúc dự án

```text
Vietnam-Stock-Prediction/
├── data/
│   ├── raw/                 # CSV đầu vào (không đưa dữ liệu lên Git)
│   ├── processed/           # Dataset đã xử lý (không đưa lên Git)
│   └── metadata/            # Danh sách mã cổ phiếu
├── notebooks/               # Notebook khám phá, tạo đặc trưng, đánh giá
├── src/
│   ├── data/                # Thu thập và tiền xử lý dữ liệu
│   ├── features/            # Chỉ báo kỹ thuật
│   ├── models/              # Các mô hình ML/DL
│   ├── train.py
│   └── evaluate.py
├── checkpoints/             # Model đã huấn luyện (không đưa lên Git)
├── reports/                 # Báo cáo và biểu đồ sinh ra
├── requirements.txt
└── README.md
```

## Yêu cầu

- Python 3.10 hoặc 3.11
- Git

## Cài đặt

Mở terminal tại thư mục `Vietnam-Stock-Prediction`:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Cài thư viện:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu dùng môi trường `.venv` đặt ở thư mục cha `PythonProject1`, hãy kích hoạt môi trường đó thay cho lệnh tạo `.venv` ở trên, rồi chạy lệnh cài requirements từ thư mục dự án.

## Dữ liệu

Đặt dữ liệu CSV cục bộ trong `data/raw/` (ví dụ `FPT.csv`, `HPG.csv`). Dữ liệu thô và file Parquet đã xử lý được loại khỏi Git để tránh đẩy nhầm dữ liệu lớn hoặc không được phép chia sẻ. Hãy kiểm tra quyền sử dụng và điều khoản của nguồn dữ liệu trước khi chia sẻ dữ liệu.

## Chạy notebook

```bash
jupyter notebook
```

Mở các notebook trong `notebooks/` theo thứ tự:

1. `01_data_exploration.ipynb`
2. `02_feature_engineering.ipynb`
3. `03_model_evaluation.ipynb`

## Đưa dự án lên GitHub

Tạo repository trên GitHub, sau đó chạy tại thư mục `Vietnam-Stock-Prediction`:

```bash
git init
git add .
git status
git commit -m "Initial project structure"
git branch -M main
git remote add origin https://github.com/<username>/<repository>.git
git push -u origin main
```

Thay `<username>` và `<repository>` bằng thông tin repository của bạn. Kiểm tra `git status` trước khi commit để chắc chắn dữ liệu cá nhân, dữ liệu cổ phiếu và model checkpoint không bị thêm vào.

## Trạng thái

Đây hiện là bộ khung ban đầu. Các module thu thập dữ liệu, xử lý, huấn luyện và đánh giá cần được triển khai thêm.
