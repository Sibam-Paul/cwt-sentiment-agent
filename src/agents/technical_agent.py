import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from src.schemas import TechnicalSnapshot


def compute_technicals(ticker: str, df_daily: pd.DataFrame) -> TechnicalSnapshot:
    df = df_daily.dropna(subset=["High", "Low", "Close", "Volume"]).copy()
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    current_price = float(close.iloc[-1])
    as_of = df.index[-1].to_pydatetime()

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = gain / loss
    rsi_val = (100 - (100 / (1 + rs))).iloc[-1]
    rsi = float(rsi_val) if not np.isnan(rsi_val) else 50.0

    # ATR(14)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_val = tr.rolling(14).mean().iloc[-1]
    atr = float(atr_val) if not np.isnan(atr_val) else current_price * 0.02
    atr_pct = atr / current_price if current_price > 0 else 0.02

    # 10-day VWAP
    tail10 = df.tail(10)
    typical = (tail10["High"] + tail10["Low"] + tail10["Close"]) / 3.0
    vwap_10d = float((typical * tail10["Volume"]).sum() / max(float(tail10["Volume"].sum()), 1.0))

    # 60-day Volume Profile Point of Control (POC)
    tail60 = df.tail(60)
    hist, bin_edges = np.histogram(tail60["Close"], bins=20, weights=tail60["Volume"])
    poc_idx = int(np.argmax(hist))
    poc_price = float((bin_edges[poc_idx] + bin_edges[poc_idx + 1]) / 2.0)

    # Swing Highs & Lows via scipy.signal.argrelextrema
    low_idxs = argrelextrema(low.values, np.less_equal, order=4)[0]
    high_idxs = argrelextrema(high.values, np.greater_equal, order=4)[0]

    # Classic Pivot fallback if swings are sparse
    prev_h = float(high.iloc[-2]) if len(df) > 1 else current_price * 1.02
    prev_l = float(low.iloc[-2]) if len(df) > 1 else current_price * 0.98
    prev_c = float(close.iloc[-2]) if len(df) > 1 else current_price
    pivot = (prev_h + prev_l + prev_c) / 3.0
    classic_s = [2 * pivot - prev_h, pivot - (prev_h - prev_l)]
    classic_r = [2 * pivot - prev_l, pivot + (prev_h - prev_l)]

    cand_s = sorted({round(float(low.iloc[i]), 2) for i in low_idxs if low.iloc[i] < current_price * 0.995}, reverse=True)
    cand_r = sorted({round(float(high.iloc[i]), 2) for i in high_idxs if high.iloc[i] > current_price * 1.005})

    supports = (cand_s + [round(x, 2) for x in classic_s if x < current_price])[:2]
    resistances = (cand_r + [round(x, 2) for x in classic_r if x > current_price])[:2]
    if len(supports) < 2:
        supports = (supports + [round(current_price * 0.97, 2), round(current_price * 0.94, 2)])[:2]
    if len(resistances) < 2:
        resistances = (resistances + [round(current_price * 1.03, 2), round(current_price * 1.06, 2)])[:2]

    return TechnicalSnapshot(
        ticker=ticker,
        current_price=round(current_price, 2),
        as_of_utc=as_of,
        rsi_14=round(rsi, 2),
        atr_14=round(atr, 2),
        atr_pct=round(atr_pct, 4),
        vwap_10d=round(vwap_10d, 2),
        poc_price=round(poc_price, 2),
        support_levels=sorted(supports, reverse=True),
        resistance_levels=sorted(resistances),
    )