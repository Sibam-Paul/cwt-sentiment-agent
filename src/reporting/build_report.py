from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from jinja2 import Template


# Initial (Light) chart tokens. The page script re-themes every figure with
# Plotly.relayout() on load and on every theme change, so these only need to
# be a sane first paint before that script runs.
_CHART_LIGHT = dict(
    paper="#FFFFFF",
    font="#14161A",
    muted="#5E6470",
    grid="#E2E1DB",
    bull="#15803D",
    bear="#B91C1C",
    accent="#1D4ED8",
    neutral="#A16207",
)

_PLOTLY_CONFIG = {"responsive": True, "displaylogo": False}


def _base_layout(title, height=380, margin=None):
    return dict(
        title=title,
        paper_bgcolor=_CHART_LIGHT["paper"],
        plot_bgcolor=_CHART_LIGHT["paper"],
        font=dict(color=_CHART_LIGHT["font"], family="IBM Plex Sans, Inter, system-ui, sans-serif"),
        xaxis=dict(gridcolor=_CHART_LIGHT["grid"], linecolor=_CHART_LIGHT["grid"],
                   zerolinecolor=_CHART_LIGHT["grid"], tickfont=dict(color=_CHART_LIGHT["muted"])),
        yaxis=dict(gridcolor=_CHART_LIGHT["grid"], linecolor=_CHART_LIGHT["grid"],
                   zerolinecolor=_CHART_LIGHT["grid"], tickfont=dict(color=_CHART_LIGHT["muted"])),
        margin=margin or dict(l=60, r=20, t=48, b=42),
        height=height,
    )


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="light" data-theme-pref="system">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CWT Multi-Exchange Sentiment and n+1 Prediction Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
<script>
(function () {
  var pref = "system";
  try { pref = localStorage.getItem("cwt-theme") || "system"; } catch (e) { pref = "system"; }
  if (["light", "dark", "night", "system"].indexOf(pref) === -1) { pref = "system"; }
  var resolved = pref;
  if (pref === "system") {
    resolved = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  document.documentElement.setAttribute("data-theme", resolved);
  document.documentElement.setAttribute("data-theme-pref", pref);
})();
</script>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    font-family: "IBM Plex Sans", "Inter", system-ui, -apple-system, sans-serif;
    background: var(--bg-canvas); color: var(--text-primary);
    margin: 0; padding: 0; line-height: 1.45;
    font-size: 15px;
  }
  :root, [data-theme="light"] {
    --bg-canvas: #F7F7F5; --bg-surface: #FFFFFF; --bg-subtle: #F0EFEA;
    --border: #E2E1DB; --text-primary: #14161A; --text-muted: #5E6470;
    --accent: #1D4ED8; --bull: #15803D; --bear: #B91C1C; --neutral: #A16207;
    color-scheme: light;
  }
  [data-theme="dark"] {
    --bg-canvas: #111317; --bg-surface: #181B22; --bg-subtle: #1F242D;
    --border: #2A303C; --text-primary: #ECEEF2; --text-muted: #9199A8;
    --accent: #60A5FA; --bull: #34D399; --bear: #F87171; --neutral: #FBBF24;
    color-scheme: dark;
  }
  [data-theme="night"] {
    --bg-canvas: #050608; --bg-surface: #0B0D11; --bg-subtle: #12151C;
    --border: #1B202A; --text-primary: #D8DCE3; --text-muted: #7A8291;
    --accent: #D99B52; --bull: #2FA877; --bear: #D96666; --neutral: #C89B42;
    color-scheme: dark;
  }
  a { color: var(--accent); }
  button, summary, a, label { cursor: pointer; }
  button:disabled { cursor: not-allowed; }
  :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .skip-link {
    position: absolute; left: 12px; top: -60px; z-index: 100;
    background: var(--bg-surface); color: var(--text-primary);
    border: 1px solid var(--border); padding: 10px 14px; min-height: 44px;
    text-decoration: none; font-weight: 600;
  }
  .skip-link:focus { top: 10px; }

  /* Top sticky utility bar: purpose is one stable row for metadata, exchange
     filtering, section anchors, and theme control on every screen size. */
  .site-head {
    position: sticky; top: 0; z-index: 50;
    background: var(--bg-surface); border-bottom: 1px solid var(--border);
  }
  .site-head-inner {
    max-width: 1440px; margin: 0 auto; padding: 8px 20px;
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px;
  }
  .brand { display: flex; flex-direction: column; min-width: 0; margin-right: auto; }
  .brand-name { font-weight: 700; font-size: 1rem; letter-spacing: -0.01em; line-height: 1.25; }
  .brand-meta { color: var(--text-muted); font-size: 0.78rem; font-family: "IBM Plex Mono", "JetBrains Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; }
  .seg {
    display: inline-flex; flex-wrap: wrap; gap: 0;
    border: 1px solid var(--border); background: var(--bg-subtle);
  }
  .seg button {
    appearance: none; border: 0; background: transparent; color: var(--text-muted);
    font: inherit; font-size: 0.85rem; font-weight: 600;
    min-height: 44px; min-width: 44px; padding: 8px 12px;
    border-right: 1px solid var(--border);
  }
  .seg button:last-child { border-right: 0; }
  .seg button:hover { color: var(--text-primary); background: var(--bg-surface); }
  .seg button[aria-pressed="true"], .seg button[aria-selected="true"] {
    color: var(--text-primary); background: var(--bg-surface);
    box-shadow: inset 0 -2px 0 var(--accent);
  }
  .head-nav { display: flex; flex-wrap: wrap; gap: 2px; }
  .head-nav a {
    display: inline-flex; align-items: center; min-height: 44px; padding: 8px 10px;
    color: var(--text-muted); text-decoration: none; font-size: 0.85rem; font-weight: 600;
  }
  .head-nav a:hover { color: var(--text-primary); }

  main { max-width: 1440px; margin: 0 auto; padding: 0 20px 32px; }
  h1 { margin: 20px 0 4px; font-size: 1.6rem; letter-spacing: -0.02em; line-height: 1.2; }
  h2 { margin: 0 0 4px; font-size: 1.08rem; letter-spacing: -0.01em; }
  .lede { color: var(--text-muted); margin: 0 0 18px; max-width: 72ch; }
  .section { padding: 18px 0 4px; border-top: 1px solid var(--border); margin-top: 18px; }
  .section-head { margin-bottom: 12px; }
  .section-note { color: var(--text-muted); font-size: 0.86rem; margin: 2px 0 0; }

  /* Executive strip: hairline dividers, not floating cards. Purpose: scan the
     four desk totals in one glance without competing with the data tables. */
  .exec-strip {
    display: grid; grid-template-columns: repeat(4, 1fr);
    background: var(--bg-surface); border: 1px solid var(--border);
    margin-bottom: 6px;
  }
  .exec-cell { padding: 14px 16px; border-left: 1px solid var(--border); min-width: 0; }
  .exec-cell:first-child { border-left: 0; }
  .exec-label { color: var(--text-muted); font-size: 0.78rem; font-weight: 600; }
  .exec-val {
    font-family: "IBM Plex Mono", "JetBrains Mono", ui-monospace, monospace;
    font-variant-numeric: tabular-nums; font-size: 1.35rem; font-weight: 600;
    margin-top: 2px; overflow-wrap: anywhere;
  }
  .exec-sub { color: var(--text-muted); font-size: 0.78rem; }

  .panel { background: var(--bg-surface); border: 1px solid var(--border); padding: 16px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .chart-scroll { overflow-x: auto; }
  .chart-scroll > div { min-width: 300px; }

  .table-scroll { overflow-x: auto; border: 1px solid var(--border); background: var(--bg-surface); }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  .leaderboard-table { min-width: 1060px; }
  .data-table { min-width: 680px; }
  :root { --header-h: 63px; }
  thead th {
    position: sticky; top: var(--header-h); z-index: 2;
    background: var(--bg-subtle); color: var(--text-muted);
    font-size: 0.74rem; font-weight: 600; text-align: left;
    padding: 9px 10px; border-bottom: 1px solid var(--border); white-space: nowrap;
  }
  th.num, td.num { text-align: right; }
  td {
    padding: 9px 10px; border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  tbody tr.data-row:hover { background: var(--bg-subtle); }
  .mono, .ticker {
    font-family: "IBM Plex Mono", "JetBrains Mono", ui-monospace, monospace;
    font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
  }
  .ticker { font-weight: 600; white-space: nowrap; }
  .num { font-family: "IBM Plex Mono", "JetBrains Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1; white-space: nowrap; }
  .muted { color: var(--text-muted); }
  .BULLISH, .LONG, .hit-true { color: var(--bull); font-weight: 600; }
  .BEARISH, .SHORT, .hit-false { color: var(--bear); font-weight: 600; }
  .NEUTRAL, .FLAT { color: var(--neutral); font-weight: 600; }
  .src-tag {
    display: inline-block; padding: 1px 6px; margin: 1px 3px 1px 0;
    border: 1px solid var(--border); background: var(--bg-subtle);
    color: var(--text-muted);
    font-family: "IBM Plex Mono", "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.7rem; line-height: 1.5; white-space: nowrap;
  }
  .alert-tag {
    display: inline-block; padding: 1px 6px; border: 1px solid var(--neutral);
    color: var(--neutral); font-size: 0.74rem; font-weight: 600; white-space: nowrap;
  }
  .thesis-row td { background: var(--bg-subtle); border-bottom: 1px solid var(--border); padding: 0; }
  .thesis-row details { padding: 6px 10px; }
  .thesis-row summary { min-height: 32px; display: flex; align-items: center; color: var(--text-muted); font-size: 0.82rem; font-weight: 600; }
  .thesis-row summary:hover { color: var(--text-primary); }
  .thesis-body { color: var(--text-muted); font-size: 0.84rem; margin: 4px 0 8px 18px; max-width: 110ch; }

  .tabs { display: flex; flex-wrap: wrap; gap: 0; margin-bottom: 14px; }
  .tablist { border: 1px solid var(--border); background: var(--bg-subtle); display: inline-flex; flex-wrap: wrap; }
  .tablist [role="tab"] {
    min-height: 44px; min-width: 44px; padding: 8px 16px;
    border: 0; border-right: 1px solid var(--border); background: transparent;
    color: var(--text-muted); font: inherit; font-size: 0.9rem; font-weight: 600;
  }
  .tablist [role="tab"]:last-child { border-right: 0; }
  .tablist [role="tab"]:hover { color: var(--text-primary); }
  .tablist [role="tab"][aria-selected="true"] { background: var(--bg-surface); color: var(--text-primary); box-shadow: inset 0 -2px 0 var(--accent); }
  .empty-note { border: 1px dashed var(--border); padding: 16px; color: var(--text-muted); background: var(--bg-surface); }
  .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }
  footer { border-top: 1px solid var(--border); color: var(--text-muted); font-size: 0.8rem; padding: 16px 20px 28px; max-width: 1440px; margin: 0 auto; }
  footer p { margin: 2px 0; }

  @media (max-width: 1080px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  @media (max-width: 1024px) {
    :root { --header-h: 117px; }
  }
  @media (max-width: 720px) {
    :root { --header-h: 0px; }
    /* A wrapped phone header is taller than a third of the viewport. Keep it
       reachable at the top of the page without pinning it over the tables. */
    .site-head { position: static; }
    main { padding: 0 12px 24px; }
    .site-head-inner { padding: 8px 12px; }
    footer { padding: 16px 12px 24px; }
    .exec-strip { grid-template-columns: 1fr 1fr; }
    .exec-cell:nth-child(3) { border-left: 0; }
    .exec-cell:nth-child(n+3) { border-top: 1px solid var(--border); }
    .panel { padding: 12px; }
    h1 { font-size: 1.35rem; }
  }
  @media (prefers-reduced-motion: reduce) {
    html { scroll-behavior: auto; }
    *, *::before, *::after { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<a class="skip-link" href="#forecast">Skip to n+1 forecast</a>

<header class="site-head">
  <div class="site-head-inner">
    <div class="brand">
      <span class="brand-name">CWT Sentiment Terminal</span>
      <span class="brand-meta">Generated {{ generated_utc }}</span>
    </div>

    <nav class="head-nav" aria-label="Report sections">
      <a href="#forecast">Forecast</a>
      <a href="#leaderboards">Leaderboards</a>
      <a href="#validation">Validation</a>
      <a href="#charts">Price charts</a>
    </nav>

    <div class="seg" role="group" aria-label="Filter leaderboards by exchange">
      <button type="button" data-exchange-filter="all" aria-pressed="true">All</button>
      <button type="button" data-exchange-filter="HKEX" aria-pressed="false">HKEX</button>
      <button type="button" data-exchange-filter="KRX" aria-pressed="false">KRX</button>
    </div>

    <div class="seg" role="group" aria-label="Theme">
      <button type="button" data-theme-choice="light" aria-pressed="false">Light</button>
      <button type="button" data-theme-choice="dark" aria-pressed="false">Dark</button>
      <button type="button" data-theme-choice="night" aria-pressed="false">Night</button>
      <button type="button" data-theme-choice="system" aria-pressed="true">System</button>
    </div>
  </div>
</header>

<main id="main">
  <h1>HKEX and KRX sentiment, n+1 forecast</h1>
  <p class="lede">Ten tracked assets. Social posts over 10 days, Exa news, and Yahoo Finance prices aligned in UTC. Prices first, forecast second, thesis only where it was written from evidence.</p>

  <div class="exec-strip" aria-label="Report totals">
    <div class="exec-cell">
      <div class="exec-label">Tracked assets</div>
      <div class="exec-val">{{ kpis.total_assets }}</div>
      <div class="exec-sub">HKEX and KRX</div>
    </div>
    <div class="exec-cell">
      <div class="exec-label">Posts, 10 days</div>
      <div class="exec-val">{{ kpis.total_mentions }}</div>
      <div class="exec-sub">Filtered financial posts</div>
    </div>
    <div class="exec-cell">
      <div class="exec-label">News articles, 10 days</div>
      <div class="exec-val">{{ kpis.total_news }}</div>
      <div class="exec-sub">Exa</div>
    </div>
    <div class="exec-cell">
      <div class="exec-label">Non-flat agent calls</div>
      <div class="exec-val">{{ kpis.active_calls }} / {{ kpis.total_assets }}</div>
      <div class="exec-sub">LONG or SHORT</div>
    </div>
  </div>

  {% if not summaries %}
  <div class="empty-note" role="status"><strong>No assets in this run.</strong> Leaderboards, forecast charts, and price charts need at least one summary row. Check the ingestion step and run again.</div>
  {% endif %}

  <section class="section" id="forecast" aria-labelledby="forecast-h">
    <div class="section-head">
      <h2 id="forecast-h">n+1 forecast</h2>
      <p class="section-note">Predicted return for the next session, all 10 tickers. Positive means the model expects a rise from the last close used in the run.</p>
    </div>
    <div class="panel chart-scroll">{{ forecast_chart_html | safe }}</div>
    <div class="grid-2" style="margin-top:16px;">
      <div class="panel chart-scroll">{{ bar_chart_html | safe }}</div>
      <div class="panel chart-scroll">{{ scatter_chart_html | safe }}</div>
    </div>
  </section>

  <section class="section" id="leaderboards" aria-labelledby="leaderboards-h">
    <div class="section-head">
      <h2 id="leaderboards-h">Leaderboards</h2>
      <p class="section-note">Sorted by social mentions, then weighted sentiment. Use the exchange filter in the top bar. Open a thesis row only when you need the reasoning.</p>
    </div>

    {% for ex_name, rows in by_exchange.items() %}
    <div data-leaderboard="{{ ex_name }}" style="margin-bottom:18px;">
      <h3 style="margin:14px 0 8px;font-size:0.95rem;">{{ ex_name }} ({{ rows | length }})</h3>
      {% if rows %}
      <div class="table-scroll">
        <table class="leaderboard-table">
          <thead>
            <tr>
              <th scope="col">Ticker</th><th scope="col">Asset</th><th scope="col" class="num">Price</th><th scope="col" class="num">Posts 10d</th><th scope="col">Sources</th>
              <th scope="col" class="num">Social</th><th scope="col" class="num">News</th><th scope="col">Direction</th>
              <th scope="col">Retail</th><th scope="col">Agent</th><th scope="col">Support / Resistance</th>
              <th scope="col" class="num">Pred. n+1</th><th scope="col" class="num">Pred. return</th><th scope="col">Alert</th>
            </tr>
          </thead>
          <tbody>
            {% for r in rows %}
            <tr class="data-row">
              <td class="ticker">{{ r.ticker }}</td>
              <td>{{ r.asset_name }}</td>
              <td class="num">{{ r.current_price }} {{ r.currency }}</td>
              <td class="num">{{ r.social_mentions_10d }}</td>
              <td>{% for src in r.sources_used %}<span class="src-tag">{{ src }}</span>{% endfor %}</td>
              <td class="num">{{ "%+.3f"|format(r.weighted_sentiment) }}</td>
              <td class="num">{{ "%+.3f"|format(r.news_sentiment) }}</td>
              <td class="{{ r.direction }}">{{ r.direction }}</td>
              <td>{{ r.retail_consensus_position }}</td>
              <td class="{{ r.agent_position }}">{{ r.agent_position }}</td>
              <td class="mono" style="font-size:0.8rem;">
                S {{ r.support_levels | join(', ') }}<br/>
                R {{ r.resistance_levels | join(', ') }}
                {% if r.crowd_price_targets %}<br/><span class="muted">Crowd {{ r.crowd_price_targets | join(', ') }}</span>{% endif %}
              </td>
              <td class="num"><strong>{{ r.predicted_price_n1 }}</strong></td>
              <td class="num">{{ "%+.2f%%"|format(r.predicted_return_n1 * 100) }}</td>
              <td>{% if r.crowding_alert %}<span class="alert-tag">{{ r.crowding_alert | replace('—', ',') | replace('–', ',') }}</span>{% else %}<span class="muted">-</span>{% endif %}</td>
            </tr>
            <tr class="thesis-row">
              <td colspan="14">
                <details>
                  <summary>Desk thesis: {{ r.ticker }}</summary>
                  <p class="thesis-body">{{ r.thesis | replace('—', ',') | replace('–', ',') }}</p>
                </details>
              </td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
      {% else %}
      <div class="empty-note" role="status">No {{ ex_name }} summaries in this run.</div>
      {% endif %}
    </div>
    {% endfor %}
  </section>

  <section class="section" id="validation" aria-labelledby="validation-h">
    <div class="section-head">
      <h2 id="validation-h">Walk-forward validation</h2>
      <p class="section-note">Five chronological expanding folds. No future bars in training data.</p>
    </div>
    {% if metrics %}
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr>
            <th scope="col">Model</th><th scope="col" class="num">RMSE (log return)</th><th scope="col" class="num">MAE</th>
            <th scope="col" class="num">Directional accuracy</th><th scope="col" class="num">Spearman IC</th><th scope="col" class="num">Net Sharpe (10 bps/bar)</th>
          </tr>
        </thead>
        <tbody>
          {% for name, m in metrics.items() %}
          <tr class="data-row">
            <td><strong>{{ name }}</strong></td>
            <td class="num">{{ m.rmse }}</td>
            <td class="num">{{ m.mae }}</td>
            <td class="num">{{ m.directional_accuracy_pct }}%</td>
            <td class="num">{{ m.spearman_ic }}</td>
            <td class="num">{{ m.annualized_sharpe }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
    {% else %}
    <div class="empty-note" role="status">No validation metrics in this run.</div>
    {% endif %}

    {% if live_verification %}
    <div style="margin-top:20px;">
      <h3 style="margin:0 0 4px;font-size:0.98rem;">Live n+1 verification: {{ live_verification.label }}</h3>
      <p class="section-note">Locked forecast checked against actual next-session closes. Directional hit rate <span class="mono"><strong>{{ live_verification.hit_rate }}%</strong></span>. Mean absolute error <span class="mono"><strong>{{ live_verification.mean_ape }}%</strong></span>.</p>
      <div class="table-scroll" style="margin-top:10px;">
        <table class="data-table">
          <thead>
            <tr>
              <th scope="col">Ticker</th><th scope="col">Exchange</th><th scope="col">Actual date</th><th scope="col" class="num">Base price</th>
              <th scope="col" class="num">Predicted n+1</th><th scope="col" class="num">Actual n+1</th><th scope="col" class="num">Actual return</th><th scope="col" class="num">Abs. error</th><th scope="col">Direction</th>
            </tr>
          </thead>
          <tbody>
            {% for v in live_verification.rows %}
            <tr class="data-row">
              <td class="ticker">{{ v.ticker }}</td>
              <td>{{ v.exchange }}</td>
              <td class="mono">{{ v.actual_date }}</td>
              <td class="num">{{ v.base_price }}</td>
              <td class="num">{{ v.predicted_price_n1 }}</td>
              <td class="num"><strong>{{ v.actual_price_n1 }}</strong></td>
              <td class="num">{{ "%+.2f%%"|format(v.actual_ret_pct) }}</td>
              <td class="num">{{ "%.2f%%"|format(v.abs_pct_error) }}</td>
              <td class="{{ 'hit-true' if v.direction_hit else 'hit-false' }}">{{ 'HIT' if v.direction_hit else 'MISS' }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>
    {% endif %}
  </section>

  <section class="section" id="charts" aria-labelledby="charts-h">
    <div class="section-head">
      <h2 id="charts-h">Price charts</h2>
      <p class="section-note">35 sessions per ticker. Dashed lines are programmatic support and resistance. Star is the n+1 target.</p>
    </div>

    <div class="tabs">
      <div class="tablist" role="tablist" aria-label="Candlestick charts by exchange">
        <button type="button" role="tab" id="tab-hkex" aria-selected="true" aria-controls="panel-hkex" data-chart-tab="HKEX">HKEX ({{ candle_charts_by_exchange['HKEX'] | length }})</button>
        <button type="button" role="tab" id="tab-krx" aria-selected="false" aria-controls="panel-krx" data-chart-tab="KRX" tabindex="-1">KRX ({{ candle_charts_by_exchange['KRX'] | length }})</button>
      </div>
    </div>

    <div role="tabpanel" id="panel-hkex" aria-labelledby="tab-hkex" data-chart-panel="HKEX">
      <div class="grid-2">
        {% for ch in candle_charts_by_exchange['HKEX'] %}
          <div class="panel chart-scroll"><p class="sr-only">HKEX candlestick chart</p>{{ ch | safe }}</div>
        {% else %}
          <div class="empty-note" role="status">No HKEX price history in this run.</div>
        {% endfor %}
      </div>
    </div>
    <div role="tabpanel" id="panel-krx" aria-labelledby="tab-krx" data-chart-panel="KRX" hidden>
      <div class="grid-2">
        {% for ch in candle_charts_by_exchange['KRX'] %}
          <div class="panel chart-scroll"><p class="sr-only">KRX candlestick chart</p>{{ ch | safe }}</div>
        {% else %}
          <div class="empty-note" role="status">No KRX price history in this run.</div>
        {% endfor %}
      </div>
    </div>
  </section>
</main>

<footer>
  <p>Sources: Futu/Moomoo, AAStocks, Daum Finance, and Telegram via Apify. News: Exa. Prices: Yahoo Finance, aligned to UTC.</p>
  <p>Generated {{ generated_utc }}. Past walk-forward results do not predict the next session.</p>
</footer>

<script>
(function () {
  "use strict";
  var THEME_KEY = "cwt-theme";
  var VALID = ["light", "dark", "night", "system"];
  var CHART_THEMES = {
    light: { paper: "#FFFFFF", font: "#14161A", muted: "#5E6470", grid: "#E2E1DB" },
    dark: { paper: "#181B22", font: "#ECEEF2", muted: "#9199A8", grid: "#2A303C" },
    night: { paper: "#0B0D11", font: "#D8DCE3", muted: "#7A8291", grid: "#1B202A" }
  };
  var media = window.matchMedia("(prefers-color-scheme: dark)");
  var currentPref = document.documentElement.getAttribute("data-theme-pref") || "system";
  if (VALID.indexOf(currentPref) === -1) { currentPref = "system"; }

  function resolve(pref) {
    if (pref === "system") { return media.matches ? "dark" : "light"; }
    return pref;
  }

  function rethemeCharts() {
    if (!window.Plotly) { return; }
    var resolved = resolve(currentPref);
    var t = CHART_THEMES[resolved] || CHART_THEMES.light;
    var nodes = document.querySelectorAll(".js-plotly-plot");
    nodes.forEach(function (gd) {
      if (!gd || !gd.data || !gd.layout) { return; }
      var update = {
        "paper_bgcolor": t.paper,
        "plot_bgcolor": t.paper,
        "font.color": t.font,
        "font.family": "IBM Plex Sans, Inter, system-ui, sans-serif",
        "xaxis.gridcolor": t.grid,
        "xaxis.linecolor": t.grid,
        "xaxis.zerolinecolor": t.grid,
        "xaxis.tickfont.color": t.muted,
        "xaxis.titlefont.color": t.font,
        "yaxis.gridcolor": t.grid,
        "yaxis.linecolor": t.grid,
        "yaxis.zerolinecolor": t.grid,
        "yaxis.tickfont.color": t.muted,
        "yaxis.titlefont.color": t.font,
        "legend.font.color": t.font
      };
      if (gd.layout.annotations) {
        for (var i = 0; i < gd.layout.annotations.length; i++) {
          update["annotations[" + i + "].font.color"] = t.font;
        }
      }
      try { Plotly.relayout(gd, update); } catch (e) { /* chart not ready yet */ }
    });
  }

  function syncThemeButtons() {
    document.querySelectorAll("[data-theme-choice]").forEach(function (btn) {
      var active = btn.getAttribute("data-theme-choice") === currentPref;
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  function applyTheme(pref, persist) {
    currentPref = VALID.indexOf(pref) !== -1 ? pref : "system";
    var resolved = resolve(currentPref);
    document.documentElement.setAttribute("data-theme", resolved);
    document.documentElement.setAttribute("data-theme-pref", currentPref);
    if (persist) {
      try { localStorage.setItem(THEME_KEY, currentPref); } catch (e) { /* storage unavailable */ }
    }
    syncThemeButtons();
    rethemeCharts();
  }

  document.querySelectorAll("[data-theme-choice]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      applyTheme(btn.getAttribute("data-theme-choice"), true);
    });
  });

  function onSystemChange() {
    if (currentPref === "system") { applyTheme("system", false); }
  }
  if (media.addEventListener) { media.addEventListener("change", onSystemChange); }
  else if (media.addListener) { media.addListener(onSystemChange); }

  /* Exchange filter for leaderboards. Native buttons, so Enter and Space work. */
  var filterButtons = document.querySelectorAll("[data-exchange-filter]");
  filterButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var choice = btn.getAttribute("data-exchange-filter");
      filterButtons.forEach(function (b) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      document.querySelectorAll("[data-leaderboard]").forEach(function (section) {
        var ex = section.getAttribute("data-leaderboard");
        section.hidden = !(choice === "all" || choice === ex);
      });
    });
  });

  /* Candlestick exchange tabs. Arrow keys move between tabs per the tab pattern. */
  var tabs = Array.prototype.slice.call(document.querySelectorAll("[data-chart-tab]"));
  function activateTab(tab, focus) {
    tabs.forEach(function (t) {
      var selected = t === tab;
      t.setAttribute("aria-selected", selected ? "true" : "false");
      t.tabIndex = selected ? 0 : -1;
      var panel = document.getElementById(t.getAttribute("aria-controls"));
      if (panel) { panel.hidden = !selected; }
    });
    if (focus) { tab.focus(); }
    var panelId = tab.getAttribute("aria-controls");
    var panel = document.getElementById(panelId);
    if (panel && window.Plotly) {
      panel.querySelectorAll(".js-plotly-plot").forEach(function (gd) {
        try { Plotly.Plots.resize(gd); } catch (e) { /* ignore */ }
      });
    }
    rethemeCharts();
  }
  tabs.forEach(function (tab, idx) {
    tab.addEventListener("click", function () { activateTab(tab, false); });
    tab.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " " || event.key === "Spacebar") {
        event.preventDefault();
        activateTab(tab, true);
        return;
      }
      var next = null;
      if (event.key === "ArrowRight") { next = tabs[(idx + 1) % tabs.length]; }
      else if (event.key === "ArrowLeft") { next = tabs[(idx - 1 + tabs.length) % tabs.length]; }
      else if (event.key === "Home") { next = tabs[0]; }
      else if (event.key === "End") { next = tabs[tabs.length - 1]; }
      if (next) { event.preventDefault(); activateTab(next, true); }
    });
  });

  syncThemeButtons();
  /* Initial load: charts must match the resolved theme immediately. */
  rethemeCharts();
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", rethemeCharts);
  }
  window.addEventListener("load", rethemeCharts);
})();
</script>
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

    if summaries:
        df_s = pd.DataFrame(summaries).sort_values("weighted_sentiment")
    else:
        df_s = pd.DataFrame(
            columns=["ticker", "exchange", "weighted_sentiment", "news_sentiment",
                     "social_mentions_10d", "predicted_return_n1", "predicted_price_n1"]
        )

    # Chart 0: n+1 predicted return comparison across all tickers.
    if not df_s.empty and "predicted_return_n1" in df_s.columns:
        df_fc = df_s.sort_values("predicted_return_n1")
        fc_returns = [float(v) * 100.0 for v in df_fc["predicted_return_n1"]]
        fig_fc = go.Figure(
            go.Bar(
                x=fc_returns,
                y=[f"{t} ({e})" for t, e in zip(df_fc["ticker"], df_fc["exchange"])],
                orientation="h",
                marker_color=[_CHART_LIGHT["bull"] if v >= 0 else _CHART_LIGHT["bear"] for v in fc_returns],
                text=[f"{v:+.2f}%" for v in fc_returns],
                textposition="auto",
            )
        )
        fig_fc.add_vline(x=0, line_color=_CHART_LIGHT["muted"], line_width=1)
        fc_layout = _base_layout(
            "n+1 Predicted Return Comparison (% next session)",
            height=420,
            margin=dict(l=110, r=72, t=48, b=42),
        )
        fc_layout["xaxis"] = dict(fc_layout["xaxis"], title="Predicted return, n+1 (%)", zerolinecolor=_CHART_LIGHT["grid"])
        fig_fc.update_layout(**fc_layout)
        fig_fc.update_yaxes(tickfont=dict(color=_CHART_LIGHT["font"]))
        forecast_chart_html = pio.to_html(fig_fc, full_html=False, include_plotlyjs=False, config=_PLOTLY_CONFIG)
    else:
        fig_fc = go.Figure()
        fc_layout = _base_layout("n+1 Predicted Return Comparison (% next session)", height=220)
        fig_fc.update_layout(**fc_layout)
        forecast_chart_html = '<p class="empty-note" role="status">No n+1 forecasts in this run.</p>'

    # Chart 1: Weighted Sentiment Bar Chart
    if not df_s.empty:
        fig_bar = go.Figure(
            go.Bar(
                x=df_s["weighted_sentiment"],
                y=df_s["ticker"],
                orientation="h",
                marker_color=[_CHART_LIGHT["bull"] if v >= 0 else _CHART_LIGHT["bear"] for v in df_s["weighted_sentiment"]],
                text=[f"{v:+.2f} ({m} posts)" for v, m in zip(df_s["weighted_sentiment"], df_s["social_mentions_10d"])],
                textposition="auto",
            )
        )
    else:
        fig_bar = go.Figure()
    bar_layout = _base_layout("Engagement-Weighted Social Sentiment, 10 days", height=380)
    bar_layout["xaxis"] = dict(bar_layout["xaxis"], title="Weighted sentiment (-1 to +1)")
    fig_bar.update_layout(**bar_layout)
    fig_bar.add_vline(x=0, line_color=_CHART_LIGHT["muted"], line_width=1)

    # Chart 2: Retail Social vs Exa Institutional News Divergence
    if not df_s.empty:
        fig_scat = go.Figure(
            go.Scatter(
                x=df_s["weighted_sentiment"],
                y=df_s["news_sentiment"],
                mode="markers+text",
                text=df_s["ticker"],
                textposition="top center",
                textfont=dict(color=_CHART_LIGHT["font"]),
                marker=dict(
                    size=[max(14, min(42, m + 10)) for m in df_s["social_mentions_10d"]],
                    color=[_CHART_LIGHT["accent"] if ex == "HKEX" else _CHART_LIGHT["neutral"] for ex in df_s["exchange"]],
                    line=dict(width=1, color=_CHART_LIGHT["font"]),
                ),
                name="Tickers",
            )
        )
    else:
        fig_scat = go.Figure()
    fig_scat.add_hline(y=0, line_dash="dot", line_color=_CHART_LIGHT["muted"])
    fig_scat.add_vline(x=0, line_dash="dot", line_color=_CHART_LIGHT["muted"])
    scat_layout = _base_layout("Social vs Exa News Sentiment", height=380)
    scat_layout["xaxis"] = dict(scat_layout["xaxis"], title="Social sentiment")
    scat_layout["yaxis"] = dict(scat_layout["yaxis"], title="Exa news sentiment")
    fig_scat.update_layout(**scat_layout)

    # Chart 3: Candlestick + programmatic S/R + n+1 target for all 10 tickers,
    # grouped by exchange for the HKEX (5) / KRX (5) tab toggle.
    candle_charts_by_exchange: dict[str, list[str]] = {"HKEX": [], "KRX": []}
    for ex in ("HKEX", "KRX"):
        for r in by_exchange.get(ex, []):
            ticker = r["ticker"]
            entry = (market_data or {}).get(ticker, {})
            df_d = entry.get("daily") if isinstance(entry, dict) else None
            if df_d is None or len(df_d) == 0:
                candle_charts_by_exchange[ex].append(
                    f'<p class="empty-note" role="status">No price history available for {ticker} in this run.</p>'
                )
                continue
            df_d = df_d.tail(35)
            fig = go.Figure(
                data=[
                    go.Candlestick(
                        x=df_d.index,
                        open=df_d["Open"],
                        high=df_d["High"],
                        low=df_d["Low"],
                        close=df_d["Close"],
                        name=ticker,
                        increasing=dict(line=dict(color=_CHART_LIGHT["bull"])),
                        decreasing=dict(line=dict(color=_CHART_LIGHT["bear"])),
                    )
                ]
            )
            for s_lvl in r["support_levels"]:
                fig.add_hline(y=s_lvl, line_dash="dash", line_color=_CHART_LIGHT["bull"], annotation_text=f"S {s_lvl}")
            for r_lvl in r["resistance_levels"]:
                fig.add_hline(y=r_lvl, line_dash="dash", line_color=_CHART_LIGHT["bear"], annotation_text=f"R {r_lvl}")

            next_dt = df_d.index[-1] + pd.Timedelta(days=1)
            fig.add_trace(
                go.Scatter(
                    x=[next_dt],
                    y=[r["predicted_price_n1"]],
                    mode="markers+text",
                    text=[f"n+1: {r['predicted_price_n1']}"],
                    textposition="top center",
                    textfont=dict(color=_CHART_LIGHT["font"]),
                    marker=dict(color=_CHART_LIGHT["neutral"], size=12, symbol="star"),
                    name="Predicted n+1",
                )
            )
            candle_layout = _base_layout(
                f"{ticker}: S/R and n+1 target",
                height=340,
                margin=dict(l=55, r=20, t=45, b=35),
            )
            candle_layout["xaxis_rangeslider_visible"] = False
            candle_layout["showlegend"] = False
            fig.update_layout(**candle_layout)
            candle_charts_by_exchange[ex].append(
                pio.to_html(fig, full_html=False, include_plotlyjs=False, config=_PLOTLY_CONFIG)
            )

    live_verification = _load_latest_verification(pred_dir)

    html = Template(HTML_TEMPLATE).render(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        kpis=kpis,
        summaries=summaries,
        by_exchange=by_exchange,
        metrics=metrics,
        live_verification=live_verification,
        forecast_chart_html=forecast_chart_html,
        bar_chart_html=pio.to_html(fig_bar, full_html=False, include_plotlyjs=False, config=_PLOTLY_CONFIG),
        scatter_chart_html=pio.to_html(fig_scat, full_html=False, include_plotlyjs=False, config=_PLOTLY_CONFIG),
        candle_charts_by_exchange=candle_charts_by_exchange,
        # Backwards-compatible alias for anything rendering the old template name.
        candle_charts=candle_charts_by_exchange["HKEX"] + candle_charts_by_exchange["KRX"],
    )
    out_path.write_text(html, encoding="utf-8")
    return out_path
