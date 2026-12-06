from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from jinja2 import Template


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CWT Multi-Exchange Sentiment & n+1 Prediction Report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; }
  body { font-family: Inter, system-ui, -apple-system, sans-serif; background:#0b1020; color:#e5e7eb; margin:0; padding:24px; line-height:1.45; }
  .container { max-width: 1360px; margin: 0 auto; }
  h1 { margin:0 0 6px 0; font-size:1.75rem; color:#f9fafb; }
  h2 { margin:0 0 14px 0; font-size:1.2rem; color:#f3f4f6; }
  .meta { color:#9ca3af; font-size:0.9rem; margin-bottom:22px; }
  .kpi-grid { display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin-bottom:22px; }
  .kpi { background:#131a30; border:1px solid #243055; border-radius:12px; padding:16px; }
  .kpi-label { color:#9ca3af; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.04em; }
  .kpi-val { font-size:1.45rem; font-weight:700; color:#f9fafb; margin-top:4px; }
  .card { background:#131a30; border:1px solid #243055; border-radius:12px; padding:18px; margin-bottom:22px; overflow-x:auto; }
  table { width:100%; border-collapse:collapse; font-size:0.86rem; }
  th, td { padding:10px 8px; border-bottom:1px solid #243055; text-align:left; vertical-align:top; }
  th { color:#93c5fd; font-weight:600; white-space:nowrap; }
  .BULLISH, .LONG, .hit-true { color:#34d399; font-weight:700; }
  .BEARISH, .SHORT, .hit-false { color:#f87171; font-weight:700; }
  .NEUTRAL, .FLAT { color:#fbbf24; font-weight:700; }
  .badge { display:inline-block; padding:3px 8px; border-radius:999px; font-size:0.74rem; background:#3b2f13; color:#fde68a; border:1px solid #854d0e; }
  .src-tag { display:inline-block; padding:2px 6px; border-radius:6px; font-size:0.72rem; background:#1e293b; color:#cbd5e1; margin:1px 2px 1px 0; }
  .thesis-row td { background:#0f1629; color:#9ca3af; font-size:0.82rem; padding:7px 10px 11px 10px; }
  .grid-2 { display:grid; grid-template-columns: 1fr 1fr; gap:18px; }
  @media (max-width: 960px) { .grid-2, .kpi-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="container">
  <h1>CrowdWisdomTrading — HKEX &amp; KRX Sentiment Price Prediction Agent</h1>
  <div class="meta">Generated: {{ generated_utc }} &nbsp;|&nbsp; Apify Sources: Futu/Moomoo, AAStocks, Daum Finance, Telegram &nbsp;|&nbsp; News: Exa AI &nbsp;|&nbsp; Prices: Yahoo Finance (UTC-Aligned)</div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Tracked Assets</div>
      <div class="kpi-val">{{ kpis.total_assets }} (2 Exchanges)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Filtered Financial Posts (10d)</div>
      <div class="kpi-val">{{ kpis.total_mentions }}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Exa News Articles (10d)</div>
      <div class="kpi-val">{{ kpis.total_news }}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Active Agent Calls</div>
      <div class="kpi-val">{{ kpis.active_calls }} / {{ kpis.total_assets }}</div>
    </div>
  </div>

  {% for ex_name, rows in by_exchange.items() %}
  <div class="card">
    <h2>{{ ex_name }} Leaderboard — Sorted by Social Mentions &amp; Sentiment Score</h2>
    <table>
      <thead>
        <tr>
          <th>Ticker</th><th>Asset</th><th>Current Price</th><th>Mentions &amp; Sources</th>
          <th>Social Sent.</th><th>News Sent.</th><th>Direction</th>
          <th>Retail Consensus</th><th>Agent Pos.</th><th>Support / Resistance</th>
          <th>Pred. n+1</th><th>Alert</th>
        </tr>
      </thead>
      <tbody>
        {% for r in rows %}
        <tr>
          <td><strong>{{ r.ticker }}</strong></td>
          <td>{{ r.asset_name }}</td>
          <td>{{ r.current_price }} {{ r.currency }}</td>
          <td>
            <strong>{{ r.social_mentions_10d }}</strong><br/>
            {% for src in r.sources_used %}<span class="src-tag">{{ src }}</span>{% endfor %}
          </td>
          <td>{{ "%+.3f"|format(r.weighted_sentiment) }}</td>
          <td>{{ "%+.3f"|format(r.news_sentiment) }}</td>
          <td class="{{ r.direction }}">{{ r.direction }}</td>
          <td>{{ r.retail_consensus_position }}</td>
          <td class="{{ r.agent_position }}">{{ r.agent_position }}</td>
          <td>
            <strong>S:</strong> {{ r.support_levels | join(', ') }}<br/>
            <strong>R:</strong> {{ r.resistance_levels | join(', ') }}
            {% if r.crowd_price_targets %}<br/><span style="color:#93c5fd;">Crowd: {{ r.crowd_price_targets | join(', ') }}</span>{% endif %}
          </td>
          <td><strong>{{ r.predicted_price_n1 }}</strong><br/>({{ "%+.2f%%"|format(r.predicted_return_n1 * 100) }})</td>
          <td>{% if r.crowding_alert %}<span class="badge">{{ r.crowding_alert }}</span>{% else %}-{% endif %}</td>
        </tr>
        <tr class="thesis-row">
          <td colspan="12"><em>AI Desk Thesis:</em> {{ r.thesis }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
  {% endfor %}

  <div class="grid-2">
    <div class="card">{{ bar_chart_html | safe }}</div>
    <div class="card">{{ scatter_chart_html | safe }}</div>
  </div>

  <div class="card">
    <h2>Out-of-Sample Walk-Forward Validation (5 Chronological Expanding Folds, Zero Leakage)</h2>
    <table>
      <thead>
        <tr>
          <th>Model</th><th>RMSE (Log Ret)</th><th>MAE</th>
          <th>Directional Accuracy</th><th>Spearman IC</th><th>Net Sharpe (10 bps/bar)</th>
        </tr>
      </thead>
      <tbody>
        {% for name, m in metrics.items() %}
        <tr>
          <td><strong>{{ name }}</strong></td>
          <td>{{ m.rmse }}</td>
          <td>{{ m.mae }}</td>
          <td>{{ m.directional_accuracy_pct }}%</td>
          <td>{{ m.spearman_ic }}</td>
          <td>{{ m.annualized_sharpe }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>

  {% if live_verification %}
  <div class="card">
    <h2>Live Out-of-Sample n+1 Forecast Verification ({{ live_verification.label }})</h2>
    <div class="meta">Locked forecast reconciled against actual next-session market closes — Directional Hit Rate: <strong>{{ live_verification.hit_rate }}%</strong> | Mean Abs % Error: <strong>{{ live_verification.mean_ape }}%</strong></div>
    <table>
      <thead>
        <tr>
          <th>Ticker</th><th>Exchange</th><th>Actual Date</th><th>Base Price</th>
          <th>Predicted n+1</th><th>Actual n+1</th><th>Actual Ret %</th><th>Abs % Error</th><th>Direction Hit</th>
        </tr>
      </thead>
      <tbody>
        {% for v in live_verification.rows %}
        <tr>
          <td><strong>{{ v.ticker }}</strong></td>
          <td>{{ v.exchange }}</td>
          <td>{{ v.actual_date }}</td>
          <td>{{ v.base_price }}</td>
          <td>{{ v.predicted_price_n1 }}</td>
          <td><strong>{{ v.actual_price_n1 }}</strong></td>
          <td>{{ "%+.2f%%"|format(v.actual_ret_pct) }}</td>
          <td>{{ "%.2f%%"|format(v.abs_pct_error) }}</td>
          <td class="{{ 'hit-true' if v.direction_hit else 'hit-false' }}">{{ 'HIT' if v.direction_hit else 'MISS' }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
  {% endif %}

  <div class="card">
    <h2>Top Discussed Assets — 35-Day Candlesticks, Programmatic S/R Levels &amp; n+1 Target</h2>
    <div class="grid-2">
      {% for ch in candle_charts %}
        <div>{{ ch | safe }}</div>
      {% endfor %}
    </div>
  </div>
</div>
</body>
</html>
"""


def _load_latest_verification(pred_dir: Path) -> dict | None:
    if not pred_dir.exists():
        return None
    files = sorted(pred_dir.glob("forecast_*_verified.csv"))
    if not files:
        return None
    latest = files[-1]
    df = pd.read_csv(latest)
    if df.empty:
        return None
    return {
        "label": latest.stem.replace("_verified", ""),
        "hit_rate": round(float(df["direction_hit"].mean() * 100.0), 1),
        "mean_ape": round(float(df["abs_pct_error"].mean()), 2),
        "rows": df.to_dict(orient="records"),
    }


def build_html_report(
    summaries: list[dict],
    metrics: dict,
    market_data: dict[str, dict[str, pd.DataFrame]],
    total_news: int,
    out_path: Path,
    pred_dir: Path = Path("data/predictions"),
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort each exchange by social mentions descending, then weighted sentiment descending
    by_exchange: dict[str, list[dict]] = {}
    for ex in ("HKEX", "KRX"):
        ex_rows = [s for s in summaries if s["exchange"] == ex]
        ex_rows.sort(key=lambda x: (x["social_mentions_10d"], x["weighted_sentiment"]), reverse=True)
        by_exchange[ex] = ex_rows

    kpis = {
        "total_assets": len(summaries),
        "total_mentions": sum(s["social_mentions_10d"] for s in summaries),
        "total_news": total_news,
        "active_calls": sum(1 for s in summaries if s["agent_position"] != "FLAT"),
    }

    # Chart 1: Weighted Sentiment Bar Chart
    df_s = pd.DataFrame(summaries).sort_values("weighted_sentiment")
    fig_bar = go.Figure(
        go.Bar(
            x=df_s["weighted_sentiment"],
            y=df_s["ticker"],
            orientation="h",
            marker_color=["#34d399" if v >= 0 else "#f87171" for v in df_s["weighted_sentiment"]],
            text=[f"{v:+.2f} ({m} posts)" for v, m in zip(df_s["weighted_sentiment"], df_s["social_mentions_10d"])],
            textposition="auto",
        )
    )
    fig_bar.update_layout(
        title="Engagement-Weighted Social Sentiment (10d)",
        xaxis_title="Weighted Sentiment (-1 to +1)",
        template="plotly_dark",
        paper_bgcolor="#131a30",
        plot_bgcolor="#131a30",
        margin=dict(l=70, r=20, t=45, b=40),
        height=380,
    )

    # Chart 2: Retail Social vs Exa Institutional News Divergence
    fig_scat = go.Figure(
        go.Scatter(
            x=df_s["weighted_sentiment"],
            y=df_s["news_sentiment"],
            mode="markers+text",
            text=df_s["ticker"],
            textposition="top center",
            marker=dict(
                size=[max(14, min(42, m + 10)) for m in df_s["social_mentions_10d"]],
                color=["#60a5fa" if ex == "HKEX" else "#c084fc" for ex in df_s["exchange"]],
                line=dict(width=1, color="#f9fafb"),
            ),
        )
    )
    fig_scat.add_hline(y=0, line_dash="dot", line_color="#6b7280")
    fig_scat.add_vline(x=0, line_dash="dot", line_color="#6b7280")
    fig_scat.update_layout(
        title="Retail Social vs. Exa News Sentiment (Blue=HKEX, Purple=KRX)",
        xaxis_title="Social Sentiment",
        yaxis_title="Exa News Sentiment",
        template="plotly_dark",
        paper_bgcolor="#131a30",
        plot_bgcolor="#131a30",
        margin=dict(l=55, r=20, t=45, b=40),
        height=380,
    )

    # Chart 3: Candlestick + Programmatic S/R + n+1 Target for Top 2 Tickers per Exchange
    candle_charts = []
    featured = by_exchange["HKEX"][:2] + by_exchange["KRX"][:2]
    for r in featured:
        df_d = market_data[r["ticker"]]["daily"].tail(35)
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=df_d.index,
                    open=df_d["Open"],
                    high=df_d["High"],
                    low=df_d["Low"],
                    close=df_d["Close"],
                    name=r["ticker"],
                )
            ]
        )
        for s_lvl in r["support_levels"]:
            fig.add_hline(y=s_lvl, line_dash="dash", line_color="#34d399", annotation_text=f"S {s_lvl}")
        for r_lvl in r["resistance_levels"]:
            fig.add_hline(y=r_lvl, line_dash="dash", line_color="#f87171", annotation_text=f"R {r_lvl}")

        next_dt = df_d.index[-1] + pd.Timedelta(days=1)
        fig.add_trace(
            go.Scatter(
                x=[next_dt],
                y=[r["predicted_price_n1"]],
                mode="markers+text",
                text=[f"n+1: {r['predicted_price_n1']}"],
                textposition="top center",
                marker=dict(color="#fbbf24", size=12, symbol="star"),
                name="Predicted n+1",
            )
        )
        fig.update_layout(
            title=f"{r['ticker']} ({r['asset_name']}) — Price, S/R & n+1 Forecast",
            template="plotly_dark",
            paper_bgcolor="#131a30",
            plot_bgcolor="#131a30",
            xaxis_rangeslider_visible=False,
            margin=dict(l=55, r=20, t=45, b=35),
            height=340,
            showlegend=False,
        )
        candle_charts.append(pio.to_html(fig, full_html=False, include_plotlyjs=False))

    live_verification = _load_latest_verification(pred_dir)

    html = Template(HTML_TEMPLATE).render(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        kpis=kpis,
        by_exchange=by_exchange,
        metrics=metrics,
        live_verification=live_verification,
        bar_chart_html=pio.to_html(fig_bar, full_html=False, include_plotlyjs=False),
        scatter_chart_html=pio.to_html(fig_scat, full_html=False, include_plotlyjs=False),
        candle_charts=candle_charts,
    )
    out_path.write_text(html, encoding="utf-8")
    return out_path