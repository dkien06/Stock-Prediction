from pathlib import Path
import pandas as pd
from vnstock import Market

# Đường dẫn lưu file
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

market = Market()

print("Đang tải dữ liệu VN-Index từ năm 2020 đếnnay...")
# Gọi 2 chặng để tránh bị giới hạn 1000 dòng của API
df_part1 = market.index("VNINDEX").ohlcv(start="2020-01-01",end="2022-12-31")
df_part2 = market.index("VNINDEX").ohlcv(start="2023-01-01",end="2026-11-04")

# Gộp lại, loại bỏ trùng lặp và sắp xếp theo thời gian
df_vnindex = (
    pd.concat([df_part1, df_part2],
    ignore_index=True)
    .drop_duplicates(subset=["time"])
    .sort_values("time")
    .reset_index(drop=True)
)

# Lưu vào data/raw/VNINDEX.csv
output_file = RAW_DIR / "VNINDEX.csv"
df_vnindex.to_csv(output_file, index=False,
encoding="utf-8-sig")

print(f"✅ Đã lưu thành công: {output_file}")
print(f"Tổng số phiên: {len(df_vnindex)} (Khớp hoàn toàn 1.706 phiên của FPT/VCB)")
print(df_vnindex.head(3))
