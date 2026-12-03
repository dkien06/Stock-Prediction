"""Tiền xử lý và kiểm định dữ liệu OHLCV cho toàn bộ cổ phiếu & VN-Index.

Chức năng chính:
1. Đọc và làm sạch từng file CSV trong `data/raw/` (xử lý BOM, trùng ngày,
   kiểm định tính hợp lệ của giá OHLC và khối lượng).
2. Chuẩn hóa dữ liệu chỉ số thị trường `VNINDEX.csv` và ghép theo ngày (`date`)
   bằng `ffill` xuôi thời gian (không rò rỉ dữ liệu tương lai).
3. Gắn nhãn nhóm ngành (`sector`) và xuất bảng tổng hợp `data/metadata/stock_symbols.csv`.
4. Lưu bảng dữ liệu sạch dạng panel ra `data/processed/clean_ohlcv_panel.parquet`.
5. Cung cấp hàm `temporal_train_val_test_split` chia tập theo mốc ngày chung có Purge Gap.

Chạy trực tiếp:
    python -m src.data.preprocessing
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
METADATA_DIR = BASE_DIR / "data" / "metadata"

DEFAULT_OUTPUT_PANEL = PROCESSED_DIR / "clean_ohlcv_panel.parquet"
DEFAULT_METADATA_CSV = METADATA_DIR / "stock_symbols.csv"

REQUIRED_OHLCV_COLS = ["open", "high", "low", "close", "volume"]

# Ánh xạ nhóm ngành cho 40 mã cổ phiếu chính (mã mới thêm sẽ tự gán "Other")
SECTOR_MAP: Dict[str, str] = {
    # Banking
    **{t: "Banking" for t in ["VCB", "BID", "CTG", "TCB", "MBB", "ACB", "VPB", "HDB", "STB", "VIB"]},
    # Securities
    **{t: "Securities" for t in ["SSI", "VND", "VCI", "MBS"]},
    # Real estate
    **{t: "RealEstate" for t in ["VIC", "VHM", "VRE", "KDH", "DXG"]},
    # Technology
    **{t: "Technology" for t in ["FPT", "CMG"]},
    # Retail and consumer
    **{t: "Retail" for t in ["MWG", "FRT", "PNJ", "MSN"]},
    # Steel and materials
    **{t: "Materials" for t in ["HPG", "HSG", "DGC"]},
    # Oil and energy
    **{t: "Energy" for t in ["GAS", "PLX", "PVS", "POW"]},
    # Food and beverage
    **{t: "FoodBeverage" for t in ["VNM", "SAB", "VHC"]},
    # Transportation and logistics
    **{t: "Logistics" for t in ["GMD", "HAH", "VSC"]},
    # Construction
    **{t: "Construction" for t in ["CTD", "VCG"]},
}


def load_raw_ohlcv(csv_path: Path, ticker: str | None = None) -> pd.DataFrame:
    """Đọc, làm sạch và kiểm định dữ liệu OHLCV của một file CSV."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False).str.lower()

    if "time" not in df.columns and "date" not in df.columns:
        raise ValueError(f"{csv_path.name}: thiếu cột thời gian ('time' hoặc 'date').")

    time_col = "time" if "time" in df.columns else "date"
    df["date"] = df[time_col].astype(str).str.strip().str[:10]

    missing_cols = [c for c in REQUIRED_OHLCV_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{csv_path.name}: thiếu cột bắt buộc {missing_cols}.")

    for col in REQUIRED_OHLCV_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sắp xếp tăng dần theo ngày và loại bỏ trùng lặp (giữ bản ghi cuối cùng của ngày đó)
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")

    # Kiểm định tính hợp lệ cơ bản (chỉ loại bỏ dòng hỏng thực sự: NaN, giá <= 0, volume < 0, high < low)
    valid_mask = (
        df[REQUIRED_OHLCV_COLS].notna().all(axis=1)
        & (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["volume"] >= 0)
        & (df["high"] >= df["low"])
    )
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        print(f"⚠️  [{csv_path.stem}] Đã loại bỏ {dropped} dòng OHLCV hỏng/thiếu.")

    df = df.loc[valid_mask, ["date"] + REQUIRED_OHLCV_COLS].reset_index(drop=True)

    # Hiệu chỉnh nhẹ lỗi nguồn dữ liệu (VCI) khi high < max(open, close) hoặc low > min(open, close)
    # Giúp giữ liên tục chuỗi ngày giao dịch và đảm bảo râu nến không bao giờ âm
    bad_envelope = (
        (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
    )
    n_repaired = int(bad_envelope.sum())
    if n_repaired > 0:
        df["high"] = df[["high", "open", "close"]].max(axis=1)
        df["low"] = df[["low", "open", "close"]].min(axis=1)
        print(f"🔧 [{csv_path.stem}] Đã hiệu chỉnh biên nến (High/Low) cho {n_repaired} phiên lệch nguồn.")

    symbol = ticker or csv_path.stem.upper()
    df.insert(1, "ticker", symbol)
    df.insert(2, "sector", SECTOR_MAP.get(symbol, "Other"))
    return df


def load_vnindex(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Đọc và chuẩn hóa chỉ số VN-Index."""
    vni_path = raw_dir / "VNINDEX.csv"
    if not vni_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file VN-Index tại {vni_path}")

    df_vni = load_raw_ohlcv(vni_path, ticker="VNINDEX")
    df_vni = df_vni[["date", "open", "high", "low", "close", "volume"]].rename(
        columns={
            "open": "vni_open",
            "high": "vni_high",
            "low": "vni_low",
            "close": "vni_close",
            "volume": "vni_volume",
        }
    )
    return df_vni


def build_clean_panel(
    raw_dir: Path = RAW_DIR,
    min_rows: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tiền xử lý toàn bộ cổ phiếu trong `raw_dir` và ghép với VN-Index.

    Returns:
        panel_df: Bảng dữ liệu sạch đã sắp xếp theo (`ticker`, `date`).
        meta_df: Bảng thống kê từng mã cổ phiếu (ticker, sector, start_date, end_date, n_rows).
    """
    csv_files = sorted([f for f in raw_dir.glob("*.csv") if f.stem.upper() != "VNINDEX"])
    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy file cổ phiếu *.csv nào trong {raw_dir}")

    df_vni = load_vnindex(raw_dir)
    vni_cols = ["vni_open", "vni_high", "vni_low", "vni_close", "vni_volume"]

    stock_dfs = []
    meta_records = []

    for csv_path in csv_files:
        df_stock = load_raw_ohlcv(csv_path)
        ticker = df_stock["ticker"].iloc[0]

        if len(df_stock) < min_rows:
            print(f"⚠️  Bỏ qua {ticker}: chỉ có {len(df_stock)} phiên (< {min_rows}).")
            continue

        # Ghép VN-Index theo ngày; điền khuyết xuôi (ffill) để không nhìn trước tương lai
        df_stock = pd.merge(df_stock, df_vni, on="date", how="left")
        df_stock[vni_cols] = df_stock[vni_cols].ffill()

        # Loại bỏ các dòng đầu (nếu có) trước ngày bắt đầu của VN-Index
        df_stock = df_stock.dropna(subset=["vni_close"]).reset_index(drop=True)

        stock_dfs.append(df_stock)
        meta_records.append(
            {
                "ticker": ticker,
                "sector": df_stock["sector"].iloc[0],
                "start_date": df_stock["date"].iloc[0],
                "end_date": df_stock["date"].iloc[-1],
                "n_rows": len(df_stock),
                "avg_volume": round(float(df_stock["volume"].mean()), 1),
            }
        )

    panel_df = (
        pd.concat(stock_dfs, ignore_index=True)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    meta_df = pd.DataFrame(meta_records).sort_values(["sector", "ticker"]).reset_index(drop=True)
    return panel_df, meta_df


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    purge_gap: int = 10,
    date_col: str = "date",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia tập Train / Val / Test theo mốc ngày chung kèm Purge Gap chống rò rỉ nhãn.

    Args:
        df: DataFrame đã có cột ngày (`date_col`).
        train_ratio: Tỷ lệ số ngày giao dịch cho tập Train.
        val_ratio: Tỷ lệ số ngày giao dịch cho tập Validation (phần còn lại là Test).
        purge_gap: Số phiên giao dịch chừa trống giữa các tập (nên >= MAX_HOLDING).
    """
    unique_dates = np.sort(df[date_col].unique())
    n_dates = len(unique_dates)

    train_end_idx = int(n_dates * train_ratio)
    val_start_idx = train_end_idx + purge_gap
    val_end_idx = int(n_dates * (train_ratio + val_ratio))
    test_start_idx = val_end_idx + purge_gap

    if val_start_idx >= val_end_idx or test_start_idx >= n_dates:
        raise ValueError("Dữ liệu quá ngắn hoặc purge_gap quá lớn để chia Train/Val/Test.")

    train_end_date = unique_dates[train_end_idx]
    val_start_date = unique_dates[val_start_idx]
    val_end_date = unique_dates[val_end_idx]
    test_start_date = unique_dates[test_start_idx]

    df_train = df[df[date_col] <= train_end_date].copy()
    df_val = df[(df[date_col] >= val_start_date) & (df[date_col] <= val_end_date)].copy()
    df_test = df[df[date_col] >= test_start_date].copy()

    return df_train, df_val, df_test


def main() -> None:
    print(f"🚀 Bắt đầu tiền xử lý dữ liệu từ: {RAW_DIR}")
    panel_df, meta_df = build_clean_panel(RAW_DIR)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    panel_df.to_parquet(DEFAULT_OUTPUT_PANEL, index=False)
    meta_df.to_csv(DEFAULT_METADATA_CSV, index=False, encoding="utf-8-sig")

    print("\n================ BÁO CÁO TIỀN XỬ LÝ ================")
    print(f"✅ File dữ liệu sạch : {DEFAULT_OUTPUT_PANEL}")
    print(f"✅ File metadata     : {DEFAULT_METADATA_CSV}")
    print(f"   - Số mã cổ phiếu  : {panel_df['ticker'].nunique()}")
    print(f"   - Số nhóm ngành   : {panel_df['sector'].nunique()}")
    print(f"   - Tổng số phiên   : {len(panel_df):,}")
    print(f"   - Khoảng ngày     : {panel_df['date'].min()} -> {panel_df['date'].max()}")
    print(f"   - Giá trị NaN     : {int(panel_df.isna().sum().sum())}")
    print("\nPhân bố số mã theo ngành:")
    print(meta_df["sector"].value_counts().to_string())


if __name__ == "__main__":
    main()
