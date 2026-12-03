from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from src.models.xgboost_model import grid_search_xgb
from src.data.preprocessing import temporal_train_val_test_split
from src.features.indicators import FEATURE_COLS, OUTPUT_FEATURES_PATH
from src.models.xgboost_model import (
    predict_signal_score,
    save_xgb_model,
    train_xgb_model,
)

BASE_DIR = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"

TAKE_PROFIT = 0.06
STOP_LOSS = -0.03
MAX_HOLDING = 10
ROUND_TRIP_FEE = 0.0035  # 0.35% thuế bán + phí giao dịch 2 chiều


def evaluate_split(
    name: str,
    df_split: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> None:
    """In nhanh ROC-AUC, PR-AUC, Win Rate và Lãi ròng cho các lệnh vượt ngưỡng."""
    y_bin = df_split["target"].to_numpy()
    ret_tb = df_split["ret_tb"].to_numpy()

    roc_auc = roc_auc_score(y_bin, scores)
    pr_auc = average_precision_score(y_bin, scores)

    mask = scores >= threshold
    n_trades = int(mask.sum())
    win_rate = y_bin[mask].mean() * 100 if n_trades > 0 else 0.0
    net_ret = (ret_tb[mask].mean() - ROUND_TRIP_FEE) * 100 if n_trades > 0 else 0.0

    print(
        f"[{name:5s}] ROC-AUC={roc_auc:.4f} | PR-AUC={pr_auc:.4f} | "
        f"Lệnh={n_trades:4d} | Win={win_rate:5.2f}% | NetRet={net_ret:+.3f}%"
    )

def main() -> None:
    df = pd.read_parquet(OUTPUT_FEATURES_PATH)
    df_train, df_val, df_test = temporal_train_val_test_split(
        df, train_ratio=0.70, val_ratio=0.15, purge_gap=MAX_HOLDING
    )

    print("🔎 Đang chạy GridSearch trên cặp (Train -> Val)...")
    model, best_params, best_val_auc = grid_search_xgb(
        X_train=df_train[FEATURE_COLS],
        y_train=df_train["tb_3cls"],
        X_val=df_val[FEATURE_COLS],
        y_val=df_val["tb_3cls"],
        y_val_bin=df_val["target"],
        mode="multiclass",
    )

    print(f"✅ Train xong XGBoost 3 lớp | Dừng sớm ở cây số: {model.best_iteration}")

    s_train = predict_signal_score(model, df_train[FEATURE_COLS], mode="multiclass", take_profit=TAKE_PROFIT, stop_loss=STOP_LOSS)
    s_val = predict_signal_score(model, df_val[FEATURE_COLS], mode="multiclass", take_profit=TAKE_PROFIT, stop_loss=STOP_LOSS)
    s_test = predict_signal_score(model, df_test[FEATURE_COLS], mode="multiclass", take_profit=TAKE_PROFIT, stop_loss=STOP_LOSS)

    val_threshold = float(np.quantile(s_val, 0.95))
    print(f"🎯 Ngưỡng EV chốt từ VAL (Top 5%): >= {val_threshold:.4f}\n")

    evaluate_split("TRAIN", df_train, s_train, threshold=val_threshold)
    evaluate_split("VAL",   df_val,   s_val,   threshold=val_threshold)
    evaluate_split("TEST",  df_test,  s_test,  threshold=val_threshold)

    ckpt_path = CHECKPOINTS_DIR / "xgb_multiclass_all.json"
    save_xgb_model(model, ckpt_path)
    print(f"\n💾 Đã lưu checkpoint: {ckpt_path}")

if __name__ == "__main__":
    main()