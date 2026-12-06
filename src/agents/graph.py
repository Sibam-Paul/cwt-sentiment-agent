import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from src.agents.sentiment_agent import (
    analyze_news_articles,
    analyze_social_posts,
    generate_ticker_thesis,
)
from src.agents.technical_agent import compute_technicals
from src.ingestion.apify_social import fetch_apify_social
from src.ingestion.exa_news import fetch_exa_news
from src.ingestion.market_data import fetch_market_data
from src.modeling.features import build_feature_panel, compute_post_weight
from src.modeling.predictor import save_live_predictions, walk_forward_evaluate_and_predict
from src.reporting.build_report import build_html_report


class PipelineState(TypedDict, total=False):
    universe: dict
    use_cache: bool
    market_data: dict
    posts: list
    articles: list
    post_sentiments: dict
    news_sentiments: dict
    technicals: dict
    panel: Any
    metrics: dict
    n1_returns: dict
    summaries: list[dict]
    report_path: str
    forecast_path: str


def ingest_node(state: PipelineState) -> PipelineState:
    u = state["universe"]
    cache = state["use_cache"]
    market_data = fetch_market_data(u, Path("data/raw/market"), use_cache=cache)
    posts = fetch_apify_social(u, Path("data/raw"), use_cache=cache)
    articles = fetch_exa_news(u, Path("data/raw"), use_cache=cache)
    return {"market_data": market_data, "posts": posts, "articles": articles}


def analyze_node(state: PipelineState) -> PipelineState:
    cache = state["use_cache"]
    post_sent = analyze_social_posts(state["posts"], Path("data/raw/post_sentiments.json"), use_cache=cache)
    news_sent = analyze_news_articles(state["articles"], Path("data/raw/news_sentiments.json"), use_cache=cache)
    technicals = {
        tk: compute_technicals(tk, frames["daily"])
        for tk, frames in state["market_data"].items()
    }
    return {"post_sentiments": post_sent, "news_sentiments": news_sent, "technicals": technicals}


def model_node(state: PipelineState) -> PipelineState:
    panel = build_feature_panel(
        state["market_data"],
        state["posts"],
        state["post_sentiments"],
        state["articles"],
        state["news_sentiments"],
        state["technicals"],
    )
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    panel.to_parquet("data/processed/feature_panel.parquet", index=False)
    metrics, n1_returns = walk_forward_evaluate_and_predict(panel)
    return {"panel": panel, "metrics": metrics, "n1_returns": n1_returns}


def synthesize_node(state: PipelineState) -> PipelineState:
    u = state["universe"]
    cache = state["use_cache"]
    thesis_cache_path = Path("data/raw/ticker_theses.json")
    cached_theses: dict[str, str] = {}
    if thesis_cache_path.exists():
        try:
            cached_theses = json.loads(thesis_cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached_theses = {}

    summaries: list[dict] = []
    updated_theses = dict(cached_theses)

    for ex_name, ex_cfg in u["exchanges"].items():
        for asset in ex_cfg["assets"]:
            tk = asset["ticker"]
            tech = state["technicals"][tk]
            tk_posts = [p for p in state["posts"] if p.ticker == tk and p.post_id in state["post_sentiments"]]
            valid = [
                (p, state["post_sentiments"][p.post_id])
                for p in tk_posts
                if state["post_sentiments"][p.post_id].is_relevant_financial
            ]

            if valid:
                weights = [compute_post_weight(p) for p, _ in valid]
                scores = [s.sentiment_score for _, s in valid]
                w_sent = float(np.average(scores, weights=weights))
                raw_sent = float(np.mean(scores))
                pos_counts = Counter(s.stated_position for _, s in valid if s.stated_position != "none")
                if pos_counts:
                    top_pos, cnt = pos_counts.most_common(1)[0]
                    retail_pos = f"{top_pos.title()} ({cnt}/{len(valid)} posts)"
                else:
                    retail_pos = f"Watching ({len(valid)} posts)"
                targets = sorted({round(t, 2) for _, s in valid for t in s.mentioned_price_targets if t > 0})[:3]
                sources = sorted({p.source for p, _ in valid})
            else:
                w_sent = raw_sent = 0.0
                retail_pos = "Low Volume / Neutral"
                targets = []
                sources = []

            tk_news = [
                state["news_sentiments"][a.article_id].sentiment_score
                for a in state["articles"]
                if a.ticker == tk and a.article_id in state["news_sentiments"]
            ]
            n_sent = float(np.mean(tk_news)) if tk_news else 0.0

            pred_ret = state["n1_returns"].get(tk, 0.0)
            pred_price = round(tech.current_price * float(np.exp(pred_ret)), 2)

            direction = "BULLISH" if w_sent > 0.10 else ("BEARISH" if w_sent < -0.10 else "NEUTRAL")

            # Risk-gated position: trade only when predicted move clears 0.25 * ATR% (min 40 bps)
            threshold = max(0.004, 0.25 * tech.atr_pct)
            agent_pos = "LONG" if pred_ret > threshold else ("SHORT" if pred_ret < -threshold else "FLAT")

            # Contrarian crowding alert
            near_res = (tech.resistance_levels[0] - tech.current_price) < 0.6 * tech.atr_14
            near_sup = (tech.current_price - tech.support_levels[0]) < 0.6 * tech.atr_14
            if w_sent > 0.55 and near_res:
                crowding = "CROWDED EUPHORIA — RESISTANCE RISK"
            elif w_sent < -0.45 and near_sup:
                crowding = "PANIC CAPITULATION — SUPPORT TEST"
            elif abs(w_sent - n_sent) > 0.50:
                crowding = "SOCIAL / NEWS DIVERGENCE"
            else:
                crowding = ""

            row = {
                "exchange": ex_name,
                "ticker": tk,
                "asset_name": asset["name"],
                "currency": ex_cfg["currency"],
                "current_price": tech.current_price,
                "as_of_utc": tech.as_of_utc.isoformat(),
                "social_mentions_10d": len(valid),
                "sources_used": sources,
                "weighted_sentiment": round(w_sent, 3),
                "raw_sentiment": round(raw_sent, 3),
                "news_sentiment": round(n_sent, 3),
                "social_news_divergence": round(w_sent - n_sent, 3),
                "direction": direction,
                "retail_consensus_position": retail_pos,
                "agent_position": agent_pos,
                "crowding_alert": crowding,
                "support_levels": tech.support_levels,
                "resistance_levels": tech.resistance_levels,
                "crowd_price_targets": targets,
                "predicted_return_n1": round(pred_ret, 5),
                "predicted_price_n1": pred_price,
            }

            if cache and tk in cached_theses:
                row["thesis"] = cached_theses[tk]
            else:
                print(f"[INFO] Synthesis Agent -> generating desk thesis for {tk}...")
                row["thesis"] = generate_ticker_thesis(row)
                updated_theses[tk] = row["thesis"]
                time.sleep(0.5)

            summaries.append(row)

    thesis_cache_path.write_text(json.dumps(updated_theses, ensure_ascii=False, indent=2), encoding="utf-8")
    forecast_path = str(save_live_predictions(summaries, Path("data/predictions")))
    return {"summaries": summaries, "forecast_path": forecast_path}


def report_node(state: PipelineState) -> PipelineState:
    out = build_html_report(
        summaries=state["summaries"],
        metrics=state["metrics"],
        market_data=state["market_data"],
        total_news=len(state["articles"]),
        out_path=Path("reports/index.html"),
    )
    return {"report_path": str(out)}


def build_pipeline():
    g = StateGraph(PipelineState)
    g.add_node("ingest", ingest_node)
    g.add_node("analyze", analyze_node)
    g.add_node("model", model_node)
    g.add_node("synthesize", synthesize_node)
    g.add_node("report", report_node)

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "analyze")
    g.add_edge("analyze", "model")
    g.add_edge("model", "synthesize")
    g.add_edge("synthesize", "report")
    g.add_edge("report", END)
    return g.compile()