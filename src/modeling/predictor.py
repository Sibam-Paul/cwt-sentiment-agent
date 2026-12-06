import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PRICE_FEATURES = ["log_ret_1", "log_ret_3", "vol_6", "dist_to_r1_atr", "dist_to_s1_atr"]
ALL_FEATURES = PRICE_FEATURES + [
    "w_sent_24h",
    "sent_momentum",
    "sent_dispersion",
    "mention_velocity",
    "news_sentiment",
    "social_news_div",
]


def _score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    # Use >= 0 comparison so 0-return naive baseline fairly reflects natural market up-bar rate (~50%)
    dir_acc = float(np.mean((y_true >= 0) == (y_pred >= 0)) * 100.0)
    ic = float(spearmanr(y_true, y_pred).statistic) if np.std(y_pred) > 1e-12 else 0.0
    # Hypothetical Long/Short strategy net of 10 bps transaction cost on active trades
    signal = np.where(np.abs(y_pred) > 1e-6, np.sign(y_pred), 0.0)
    strat = signal * y_true - (np.abs(signal) * 0.001)
    sharpe = float((np.mean(strat) / (np.std(strat) + 1e-9)) * np.sqrt(252 * 6)) if np.any(signal != 0) else 0.0
    return {
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "directional_accuracy_pct": round(dir_acc, 2),
        "spearman_ic": round(0.0 if np.isnan(ic) else ic, 4),
        "annualized_sharpe": round(sharpe, 2),
    }


def walk_forward_evaluate_and_predict(panel: pd.DataFrame) -> tuple[dict, dict[str, float]]:
    # Separate labeled training/CV history from the latest live row per ticker (target is NaN)
    hist = panel.dropna(subset=ALL_FEATURES + ["target_next_log_ret"]).sort_values("bar_close_utc").reset_index(drop=True)
    latest_rows = panel.sort_values("bar_close_utc").groupby("ticker").tail(1).copy()
    latest_rows[ALL_FEATURES] = latest_rows[ALL_FEATURES].fillna(0.0)

    unique_times = np.sort(hist["bar_close_utc"].unique())
    n_folds = 5
    fold_edges = np.array_split(unique_times, n_folds + 1)

    preds = {"naive_random_walk": [], "price_only_ridge": [], "sentiment_ridge": [], "sentiment_lgbm": []}
    y_actuals = []

    for f in range(1, len(fold_edges)):
        train_cutoff = fold_edges[f - 1][-1]
        test_times = set(fold_edges[f])

        tr = hist[hist["bar_close_utc"] <= train_cutoff]
        te = hist[hist["bar_close_utc"].isin(test_times)]
        if len(tr) < 30 or len(te) == 0:
            continue

        y_tr = tr["target_next_log_ret"].values
        y_te = te["target_next_log_ret"].values
        y_actuals.extend(y_te.tolist())

        # 1. Baseline A: Naive Random Walk (0% predicted return)
        preds["naive_random_walk"].extend(np.zeros_like(y_te).tolist())

        # 2. Baseline B: Price & Technicals Only (Ridge)
        m_price = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
        m_price.fit(tr[PRICE_FEATURES], y_tr)
        preds["price_only_ridge"].extend(m_price.predict(te[PRICE_FEATURES]).tolist())

        # 3. Model C: Social Sentiment + Exa News + Price (Ridge)
        m_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0))])
        m_ridge.fit(tr[ALL_FEATURES], y_tr)
        preds["sentiment_ridge"].extend(m_ridge.predict(te[ALL_FEATURES]).tolist())

        # 4. Model D: Social Sentiment + Exa News + Price (Shallow Regularized LightGBM)
        m_lgb = lgb.LGBMRegressor(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.05,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        m_lgb.fit(tr[ALL_FEATURES], y_tr)
        preds["sentiment_lgbm"].extend(m_lgb.predict(te[ALL_FEATURES]).tolist())

    y_arr = np.array(y_actuals)
    metrics = {name: _score_predictions(y_arr, np.array(p)) for name, p in preds.items()}

    # Train final ensemble on full labeled history to forecast next session (n+1)
    final_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0))])
    final_ridge.fit(hist[ALL_FEATURES], hist["target_next_log_ret"])

    final_lgb = lgb.LGBMRegressor(
        n_estimators=60,
        max_depth=3,
        learning_rate=0.05,
        min_child_samples=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    final_lgb.fit(hist[ALL_FEATURES], hist["target_next_log_ret"])

    # Ensemble hourly forecast scaled to 1 full trading session (~6h) and conservatively clipped to ±6%
    r_pred = 0.5 * final_ridge.predict(latest_rows[ALL_FEATURES]) + 0.5 * final_lgb.predict(latest_rows[ALL_FEATURES])
    n1_returns: dict[str, float] = {}
    for tk, val in zip(latest_rows["ticker"].values, r_pred):
        n1_returns[tk] = float(np.clip(val * np.sqrt(6.0), -0.06, 0.06))

    return metrics, n1_returns


def save_live_predictions(summaries: list[dict], pred_dir: Path) -> Path:
    pred_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_file = pred_dir / f"forecast_{ts}.json"
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "predictions": [
            {
                "ticker": s["ticker"],
                "exchange": s["exchange"],
                "base_price": s["current_price"],
                "predicted_return_n1": s["predicted_return_n1"],
                "predicted_price_n1": s["predicted_price_n1"],
                "agent_position": s["agent_position"],
            }
            for s in summaries
        ],
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file


def verify_live_predictions(forecast_file: Path) -> pd.DataFrame:
    import yfinance as yf

    data = json.loads(forecast_file.read_text(encoding="utf-8"))
    rows = []
    for p in data["predictions"]:
        hist = yf.Ticker(p["ticker"]).history(period="5d", interval="1d")
        actual_close = round(float(hist["Close"].iloc[-1]), 2)
        actual_date = hist.index[-1].strftime("%Y-%m-%d")
        actual_ret = (actual_close - p["base_price"]) / p["base_price"]
        err_pct = abs(actual_close - p["predicted_price_n1"]) / actual_close * 100.0
        dir_hit = (actual_ret >= 0) == (p["predicted_return_n1"] >= 0)
        rows.append({
            "ticker": p["ticker"],
            "exchange": p["exchange"],
            "actual_date": actual_date,
            "base_price": p["base_price"],
            "predicted_price_n1": p["predicted_price_n1"],
            "actual_price_n1": actual_close,
            "actual_ret_pct": round(actual_ret * 100.0, 2),
            "abs_pct_error": round(err_pct, 2),
            "direction_hit": bool(dir_hit),
        })
    df = pd.DataFrame(rows)
    out_csv = forecast_file.with_name(forecast_file.stem + "_verified.csv")
    df.to_csv(out_csv, index=False)
    return df