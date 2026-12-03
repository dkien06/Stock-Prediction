"""
Tính toán 30 đặc trưng và gán nhãn Triple Barrier cho toàn bộ cổ phiếu
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PANEL_PATH = PROCESSED_DIR / "clean_ohlcv_panel.parquet"
OUTPUT_FEATURES_PATH = PROCESSED_DIR / "features_triple_barrier.parquet"

#Danh sách 24 đặc trưng 
BASE_FEATURES = [
        # Nhóm 1: Động lượng & Xu hướng (11)
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
    "dist_sma20", "dist_sma50", "sma20_sma50_ratio",
    "rsi_norm", "macd_norm", "macd_hist_norm",
    # Nhóm 2: Độ nén & Biến động (4)
    "natr_14", "hl_range", "bb_width", "bb_pos",
    # Nhóm 3: Dòng tiền & Khối lượng (2)
    "vol_ratio_20", "vol_zscore_20",
    # Nhóm 4: Cấu trúc nến (3)
    "body_ratio", "upper_shadow", "lower_shadow",
    # Nhóm 5: Bối cảnh thị trường & Alpha (4)
    "vni_ret_5d", "vni_vol_20d", "alpha_5d", "alpha_20d",
]

# 6 cột gốc sẽ được xếp hạng chéo trong cùng 1 ngày giữa 40 mã
CS_RANK_SOURCE_COLS = ["ret_5d", "ret_20d", "rsi_norm", "vol_ratio_20", "natr_14", "dist_sma20"]
CS_FEATURES = [f"cs_rank_{c}" for c in CS_RANK_SOURCE_COLS]

FEATURE_COLS = BASE_FEATURES + CS_FEATURES

def add_vnindex_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    vni = (
        panel_df[["date", "vni_close"]]
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    vni_ret_1d = np.log(vni["vni_close"] / vni["vni_close"].shift(1))
    vni["vni_ret_5d"] = np.log(vni["vni_close"]/vni["vni_close"].shift(5))
    vni["vni_ret_20d"] = np.log(vni["vni_close"]/vni["vni_close"].shift(20))
    vni["vni_vol_20d"] = vni_ret_1d.rolling(window=20).std()

    vni_cols = ["vni_ret_5d", "vni_ret_20d", "vni_vol_20d"]
    return pd.merge(panel_df, vni[["date"] + vni_cols], on="date", how="left")

def add_stock_features(df:pd.DataFrame)->pd.DataFrame:
    """Tính toàn bộ đặc trưng và alpha cho Dataframe của 1 mã"""
    df = df.sort_values("date").copy()

    c, o, h, l, v = df["close"], df["open"], df["high"], df["low"], df["volume"]

    for p in [1, 3, 5, 10, 20]:
        df[f"ret_{p}d"] = np.log(c / c.shift(p))

    sma20 = c.rolling(window=20).mean()
    sma50 = c.rolling(window=50).mean()
    df["dist_sma20"] = c / sma20 - 1.0
    df["dist_sma50"] = c / sma50 - 1.0

    df["sma20_sma50_ratio"] = sma20/sma50-1.0

    delta = c.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rsi_14 = 100.0 - (100.0 / (1.0 + avg_gain/(avg_loss+1e-10)))
    df["rsi_norm"] = (rsi_14 - 50.0) / 50.0

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12-ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    df["macd_norm"] = macd_line / c
    df["macd_hist_norm"] = (macd_line - signal_line) / c #chưa chắc học được việc macd nó cắt signal_line

    #Nhóm 2
    prev_close = c.shift(1)
    tr = pd.concat(
        [h-l, (h-prev_close).abs(), (l-prev_close).abs()], axis=1
    ).max(axis=1)

    atr_14 = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    df["natr_14"] = atr_14/c
    df["hl_range"] = (h-l)/c

    std20 = c.rolling(window=20).std()
    df["bb_width"] = (4 * std20) / (sma20 + 1e-10)
    df["bb_pos"] = (c-sma20) / (2 *std20 + 1e-10)

    #Nhóm 3
    vol_mean20 = v.rolling(window=20).mean()
    vol_std20 = v.rolling(window=20).std()
    df["vol_ratio_20"] = v/(vol_mean20 + 1e-10)
    df["vol_zscore_20"] = (v-vol_mean20)/(vol_std20+1e-10)

    #Nhóm 4
    candle_range = h - l
    body_top = np.maximum(c, o)
    body_bot = np.minimum(c, o)
    df["body_ratio"] = np.where(candle_range > 0, (c-o)/candle_range, 0.0)
    df["upper_shadow"] = np.where(candle_range > 0, (h-body_top)/candle_range, 0.0)
    df["lower_shadow"] = np.where(candle_range > 0, (body_bot-l)/candle_range, 0.0)

    df["alpha_5d"] = df["ret_5d"] - df["vni_ret_5d"]
    df["alpha_20d"] = df["ret_20d"] - df["vni_ret_20d"]

    high_20 = c.shift(1).rolling(window=20).max()
    df["is_breakout"] = ((c > high_20) & (df["vol_ratio_20"] > 1.2)).astype(int)

    return df

def add_triple_barrier_labels(
    df: pd.DataFrame,
    take_profit: float = 0.06,
    stop_loss: float = -0.03,
    max_holding: int = 10
) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    close_arr= df["close"].to_numpy()
    n = len(close_arr)

    tb_3cls = np.full(n, np.nan)
    ret_tb = np.full(n, np.nan)

    for i in range(n - max_holding):
        entry = close_arr[i]
        rets = (close_arr[i + 1 : i + 1 + max_holding] - entry) / entry
        tp_hits = np.where(rets >= take_profit)[0]
        sl_hits =np.where(rets <= stop_loss)[0]
        tp_day = tp_hits[0] if len(tp_hits) > 0 else 999
        sl_day = sl_hits[0] if len(sl_hits) > 0 else 999

        if tp_day < sl_day:
            tb_3cls[i] = 2
            ret_tb[i] = rets[tp_day]
        elif sl_day < tp_day:
            tb_3cls[i] = 0
            ret_tb[i] = rets[sl_day]
        else:
            tb_3cls[i] = 1
            ret_tb[i] = rets[-1]

    df["tb_3cls"] = tb_3cls
    df["ret_tb"] = ret_tb
    df["target"] = np.where(df["tb_3cls"].isna(), np.nan, (df["tb_3cls"] == 2).astype(float))
    return df

def add_cross_sectional_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Tính 6 đặc trưng xếp hạng chéo trong cùng một ngày giữa toàn bộ cổ phiếu, zero centered"""
    panel_df = panel_df.copy()
    for col in CS_RANK_SOURCE_COLS:
        panel_df[f"cs_rank_{col}"] = panel_df.groupby("date")[col].rank(pct=True) - 0.5
    return panel_df

def build_feature_dataset(
    input_path: Path = INPUT_PANEL_PATH,
    output_path: Path = OUTPUT_FEATURES_PATH,
    take_profit: float = 0.06,
    stop_loss: float = -0.03,
    max_holding: int = 10,
) -> pd.DataFrame:
    """Chạy trọn bộ pipeline tính 30 đặc trưng + nhãn Triple Barrier cho toàn bộ cổ phiếu."""
    panel_df = pd.read_parquet(input_path)
    panel_df = add_vnindex_features(panel_df)

    # Tính đặc trưng kỹ thuật & nhãn Triple Barrier riêng lẻ cho từng mã
    stock_dfs = []
    for _, group in panel_df.groupby("ticker", sort=True):
        df_feat = add_stock_features(group)  # Đổi thành add_stock_features nếu bạn thêm 's'
        df_labeled = add_triple_barrier_labels(
            df_feat,
            take_profit=take_profit,
            stop_loss=stop_loss,
            max_holding=max_holding,
        )
        stock_dfs.append(df_labeled)

    full_df = pd.concat(stock_dfs, ignore_index=True)
    full_df = add_cross_sectional_features(full_df)

    # Chọn cột sạch và loại bỏ các dòng NaN (warm-up đầu chuỗi + 10 phiên cuối chưa có nhãn)
    keep_cols = (
        ["date", "ticker", "sector", "close"]
        + FEATURE_COLS
        + ["is_breakout", "tb_3cls", "ret_tb", "target"]
    )
    clean_df = (
        full_df[keep_cols]
        .dropna()
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    clean_df["tb_3cls"] = clean_df["tb_3cls"].astype(int)
    clean_df["target"] = clean_df["target"].astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(output_path, index=False)
    return clean_df


def main() -> None:
    print(f"🚀 Đang tính đặc trưng & gán nhãn Triple Barrier từ: {INPUT_PANEL_PATH}")
    df = build_feature_dataset()
    print("\n================ BÁO CÁO FEATURE ENGINEERING ================")
    print(f"✅ File đầu ra      : {OUTPUT_FEATURES_PATH}")
    print(f"   - Tổng số mẫu    : {len(df):,} | Số mã: {df['ticker'].nunique()}")
    print(f"   - Số đặc trưng   : {len(FEATURE_COLS)}")
    print(f"   - Khoảng ngày    : {df['date'].min()} -> {df['date'].max()}")
    print(f"   - Tỷ lệ Win (TP) : {df['target'].mean() * 100:.2f}%")
    print(f"   - Số phiên Break : {int(df['is_breakouxt'].sum()):,}")
    print(f"   - Kiểm tra NaN   : {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
    