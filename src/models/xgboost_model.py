from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
from xgboost import XGBClassifier  
from itertools import product
from sklearn.metrics import roc_auc_score

ModelMode = Literal["binary", "multiclass"]

def build_xgb_model(
    mode: ModelMode = "multiclass",
    max_depth: int = 3,
    min_child_weight: int = 50,
    reg_lambda: float = 10.0,
    random_state: int = 42,
) -> XGBClassifier:
    common_params = dict(
        n_estimators=500,
        max_depth=max_depth,
        learning_rate=0.02,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        early_stopping_rounds=30,
        random_state=random_state,
        n_jobs=-1,
    )

    if mode == "multiclass":
        return XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            **common_params,
        )
    if mode == "binary":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            **common_params,
        )
    raise ValueError(f"Mode không hợp lệ: {mode}")

def train_xgb_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    mode: ModelMode = "multiclass",
    max_depth: int = 3,
    min_child_weight: int =50,
    reg_lambda: float = 10.0,
    random_state: int = 42,
)->XGBClassifier:
    model = build_xgb_model(mode=mode, max_depth=max_depth, min_child_weight=min_child_weight, reg_lambda=reg_lambda, random_state=random_state)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model

def predict_signal_score(model: XGBClassifier, X: pd.DataFrame, mode: ModelMode = "multiclass",
                         take_profit: float = 0.06,
                         stop_loss: float = -0.03) -> np.ndarray:
    probs = model.predict_proba(X)
    if mode == "binary":
        return  probs[:, 1]
    if mode == "multiclass":
        return probs[:,2] * take_profit + probs[:, 0]*stop_loss
    raise ValueError("Mode không hợp lệ")

def save_xgb_model(model: XGBClassifier, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))
    return path

def load_xgb_model(path: Path)->XGBClassifier:
    model = XGBClassifier()
    model.load_model(str(path))
    return model

def grid_search_xgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    y_val_bin: pd.Series,
    mode: ModelMode = "multiclass",
    param_grid: dict | None = None
) -> tuple[XGBClassifier, dict, float]:
    if param_grid is None:
        param_grid = {
            "max_depth": [2, 3, 4],
            "min_child_weight": [30, 50, 100],
            "reg_lambda": [5.0, 10.0]
        }

    best_model = None
    best_params = {}
    best_val_auc = -1.0

    keys = list(param_grid.keys())
    for values in product(*param_grid.values()):
        params = dict(zip(keys, values))
        model = train_xgb_model(
            X_train, y_train, X_val, y_val,
            mode=mode,
            max_depth = params["max_depth"],
            min_child_weight=params["min_child_weight"],
            reg_lambda=params["reg_lambda"]
        )

        val_scores = predict_signal_score(model, X_val, mode=mode)
        val_auc = float(roc_auc_score(y_val_bin, val_scores))

        print(f"  Thử {params} -> Val AUC = {val_auc:.4f} (best_iter={model.best_iteration})")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_params = params
            best_model = model

    print(f"\n🏆 Bộ tham số tốt nhất trên VAL: {best_params} (Val AUC = {best_val_auc:.4f})")
    return best_model, best_params, best_val_auc
