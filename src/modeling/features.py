import numpy as np
import pandas as pd
from src.schemas import NewsArticle, NewsSentiment, PostSentiment, SocialPost, TechnicalSnapshot


def _to_utc_ts(dt) -> pd.Timestamp:
    ts = pd.Timestamp(dt)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def compute_post_weight(post: SocialPost) -> float:
    return float(
        1.0
        + np.log1p(max(post.likes, 0) + 2.0 * max(post.reposts, 0) + 0.1 * max(post.views, 0))
        + 0.5 * np.log1p(max(post.author_followers, 0))
    )


def build_feature_panel(
    market_data: dict[str, dict[str, pd.DataFrame]],
    posts: list[SocialPost],
    post_sentiments: dict[str, PostSentiment],
    articles: list[NewsArticle],
    news_sentiments: dict[str, NewsSentiment],
    technicals: dict[str, TechnicalSnapshot],
) -> pd.DataFrame:
    # Build tidy tables of relevant scored social posts & Exa news
    post_rows = []
    for p in posts:
        ps = post_sentiments.get(p.post_id)
        if not ps or not ps.is_relevant_financial:
            continue
        post_rows.append({
            "ticker": p.ticker,
            "created_utc": _to_utc_ts(p.created_utc),
            "score": float(ps.sentiment_score),
            "conviction": float(ps.conviction),
            "weight": compute_post_weight(p),
        })
    df_posts = pd.DataFrame(post_rows)

    news_rows = []
    for a in articles:
        ns = news_sentiments.get(a.article_id)
        if not ns:
            continue
        news_rows.append({
            "ticker": a.ticker,
            "published_utc": _to_utc_ts(a.published_utc),
            "score": float(ns.sentiment_score),
        })
    df_news = pd.DataFrame(news_rows)

    panel_frames = []
    for ticker, frames in market_data.items():
        df_h = frames["hourly"].dropna(subset=["Close"]).copy()
        if len(df_h) < 12:
            continue

        # Ensure UTC index
        if df_h.index.tz is None:
            df_h.index = df_h.index.tz_localize("UTC")
        else:
            df_h.index = df_h.index.tz_convert("UTC")

        # Stationary returns & volatility context; target = next-bar log return
        close_s = df_h["Close"].astype(float)
        df_h["log_ret_1"] = np.log(close_s / close_s.shift(1))
        df_h["log_ret_3"] = np.log(close_s / close_s.shift(3))
        df_h["vol_6"] = df_h["log_ret_1"].rolling(6).std()
        df_h["target_next_log_ret"] = np.log(close_s.shift(-1) / close_s)

        tk_posts = df_posts[df_posts["ticker"] == ticker] if not df_posts.empty else pd.DataFrame()
        tk_news = df_news[df_news["ticker"] == ticker] if not df_news.empty else pd.DataFrame()
        tech = technicals[ticker]
        s1 = tech.support_levels[0]
        r1 = tech.resistance_levels[0]

        rows = []
        for ts, row in df_h.iterrows():
            bar_close_utc = ts + pd.Timedelta(hours=1)
            win_24h = bar_close_utc - pd.Timedelta(hours=24)
            win_5d = bar_close_utc - pd.Timedelta(days=5)

            # STRICT LEAKAGE GUARD: Only posts & news published <= bar_close_utc
            if not tk_posts.empty:
                p24 = tk_posts[(tk_posts["created_utc"] > win_24h) & (tk_posts["created_utc"] <= bar_close_utc)]
                p5d = tk_posts[(tk_posts["created_utc"] > win_5d) & (tk_posts["created_utc"] <= bar_close_utc)]
                max_post_ts = p24["created_utc"].max() if not p24.empty else pd.NaT
            else:
                p24 = p5d = pd.DataFrame()
                max_post_ts = pd.NaT

            w_sent_24h = float(np.average(p24["score"], weights=p24["weight"])) if not p24.empty else 0.0
            w_sent_5d = float(np.average(p5d["score"], weights=p5d["weight"])) if not p5d.empty else 0.0
            sent_disp = float(p24["score"].std()) if len(p24) > 1 else 0.0
            mentions_24h = float(len(p24))
            mentions_5d_avg = float(len(p5d)) / 5.0
            mention_vel = (mentions_24h - mentions_5d_avg) / (mentions_5d_avg + 1.0)

            if not tk_news.empty:
                n72 = tk_news[
                    (tk_news["published_utc"] > bar_close_utc - pd.Timedelta(hours=72))
                    & (tk_news["published_utc"] <= bar_close_utc)
                ]
                news_sent = float(n72["score"].mean()) if not n72.empty else 0.0
            else:
                news_sent = 0.0

            close_p = float(row["Close"])
            rows.append({
                "ticker": ticker,
                "bar_open_utc": ts,
                "bar_close_utc": bar_close_utc,
                "max_post_ts_utc": max_post_ts,
                "close": close_p,
                "log_ret_1": row["log_ret_1"],
                "log_ret_3": row["log_ret_3"],
                "vol_6": row["vol_6"],
                "w_sent_24h": w_sent_24h,
                "sent_momentum": w_sent_24h - w_sent_5d,
                "sent_dispersion": sent_disp,
                "mention_velocity": mention_vel,
                "news_sentiment": news_sent,
                "social_news_div": w_sent_24h - news_sent,
                "dist_to_r1_atr": (r1 - close_p) / max(tech.atr_14, 1e-6),
                "dist_to_s1_atr": (close_p - s1) / max(tech.atr_14, 1e-6),
                "target_next_log_ret": row["target_next_log_ret"],
            })
        panel_frames.append(pd.DataFrame(rows))

    panel = pd.concat(panel_frames, ignore_index=True).sort_values("bar_close_utc").reset_index(drop=True)
    return panel