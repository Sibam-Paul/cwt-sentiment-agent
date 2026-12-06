from datetime import datetime, timezone
import numpy as np
import pandas as pd

from src.agents.technical_agent import compute_technicals
from src.modeling.features import build_feature_panel
from src.schemas import PostSentiment, SocialPost


def test_zero_lookahead_leakage():
    idx = pd.date_range("2026-12-01 01:00", periods=20, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {"Open": 100.0, "High": 102.0, "Low": 98.0, "Close": np.linspace(100, 105, 20), "Volume": 1000},
        index=idx,
    )
    # A bullish post published at 18:30 UTC must NEVER appear in bars closing before 18:30 UTC
    future_post = SocialPost(
        post_id="p_future",
        exchange="HKEX",
        ticker="0700.HK",
        source="moomoo",
        created_utc=datetime(2026, 12, 1, 18, 30, tzinfo=timezone.utc),
        text="Tencent 爆升 target 420",
        likes=50,
    )
    sent = {
        "p_future": PostSentiment(
            post_id="p_future",
            is_relevant_financial=True,
            sentiment_score=0.95,
            direction="bullish",
            conviction=0.9,
            stated_position="long",
            sarcasm_detected=False,
        )
    }
    tech = {"0700.HK": compute_technicals("0700.HK", df)}

    panel = build_feature_panel({"0700.HK": {"daily": df, "hourly": df}}, [future_post], sent, [], {}, tech)

    # Guard 1: No bar can consume a post timestamp strictly after bar_close_utc
    non_null = panel.dropna(subset=["max_post_ts_utc"])
    assert len(non_null) > 0
    assert (non_null["max_post_ts_utc"] <= non_null["bar_close_utc"]).all()

    # Guard 2: Bars closing before 18:30 UTC must have 0.0 sentiment
    early_bars = panel[panel["bar_close_utc"] < pd.Timestamp("2026-12-01 18:30:00+00:00")]
    assert (early_bars["w_sent_24h"] == 0.0).all()