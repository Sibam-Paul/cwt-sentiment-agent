# CWT Multi-Exchange Sentiment & n+1 Price Prediction Agent (HKEX + KRX)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![Apify](https://img.shields.io/badge/Scraping-Apify-00C389)](https://apify.com/)
[![Exa AI](https://img.shields.io/badge/News-Exa%20AI-4F46E5)](https://exa.ai/)
[![Live Dashboard](https://img.shields.io/badge/Visual%20Report-GitHub%20Pages-22C55E)](https://sibam-paul.github.io/cwt-sentiment-agent/)

A production-structured, **LangGraph**-orchestrated Python AI agent pipeline that ingests multi-source retail social sentiment (**Apify**), institutional financial news (**Exa AI**), and UTC-aligned market OHLCV data (**Yahoo Finance**) across **10 liquid equities** spanning **HKEX (Hang Seng)** and **KRX (KOSPI)**. The system parses Cantonese, Korean, and English trader posts via structured LLM outputs, computes programmatic Support/Resistance levels, forecasts next-session ($n+1$) prices using leak-free walk-forward validation, and publishes an interactive visual dashboard.

> **Live Interactive Visual Report:** https://sibam-paul.github.io/cwt-sentiment-agent/

---

## Key Engineering & Quantitative Highlights

* **Full Multi-Exchange Coverage (10 Assets, 2+ Social Sources Each):** Covers 5 high-volume HKEX blue chips (`0700.HK`, `9988.HK`, `3690.HK`, `1810.HK`, `1211.HK`) via **Futu/Moomoo Community**, **AAStocks**, and **Telegram**, plus 5 KRX leaders (`005930.KS`, `000660.KS`, `035420.KS`, `035720.KS`, `005380.KS`) via **Daum Finance** and **Telegram** (with an additional **Naver Finance** mobile JSON adapter), complemented by 10-day **Exa AI** news highlights.
* **Multilingual Retail Slang & Noise-Filtering Agent:** Uses batched structured JSON outputs (`google-genai` `gemini-3.5-flash-lite` + **Pydantic v2**) augmented with a domain lexicon for HK Cantonese (*插水, 蟹貨, 接火棒, 燈神, 撈底*) and KR KRX (*떡상, 떡락, 물렸다, 존버, 개미털기*) trader slang—filtering **441 raw scraped records** down to **210 high-signal financial posts** while extracting stated positions, conviction, sarcasm, and crowd price targets.
* **Programmatic Technicals & Contrarian Risk Controls:** Computes multi-method Support/Resistance (**Swing Extrema** via `scipy.signal.argrelextrema`, **60-day Volume Profile Point of Control**, and **Classic Pivots**), **RSI(14)**, **ATR(14)**, and **10-day VWAP**. Gates live `LONG`/`SHORT`/`FLAT` calls behind an ATR volatility hurdle and flags **Crowded Euphoria**, **Panic Capitulation**, and **Social-vs-News Divergence** setups.
* **Zero Look-Ahead Leakage (Automated Guard):** Normalizes HKT (`UTC+8`), KST (`UTC+9`), and relative timestamps into UTC at ingestion and strictly enforces `post_utc <= bar_close_utc` across all rolling feature windows, verified by `tests/test_no_leakage.py`.
* **Honest Walk-Forward Ablation & Live $n+1$ Verification:** Evaluates 4 models across 5 chronological expanding folds on a 905-row hourly panel and includes a git-timestamped CLI verifier (`verify-n1`) to reconcile locked forecasts against actual next-day exchange closes.
* **Instant Offline Reproducibility + Full Live Mode:** Raw Apify, Exa, market, and LLM snapshots are cached under `data/raw/`, enabling reviewers to reproduce the complete pipeline and HTML report in ~3 seconds via `--use-cache` or trigger fresh Apify/Exa scrapes live.

---

## System Architecture

```text
                        ┌─────────────────────────────────────────┐
                        │           config/universe.yaml          │
                        │  10 Assets (HKEX + KRX), Keywords, UTC  │
                        └────────────────────┬────────────────────┘
                                             ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  NODE 1: INGESTION (src/ingestion/)                                               │
│  ├── apify_social.py  -> Official Apify Actors (Playwright + Cheerio), 10d window │
│  ├── exa_news.py      -> Exa AI Semantic News + Highlights (10d, 80 articles)     │
│  └── market_data.py   -> Yahoo Finance (90d daily + 14d 1h OHLCV, UTC-normalized) │
└────────────────────────────────────────────┬──────────────────────────────────────┘
                                             ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  NODE 2: ANALYSIS AGENTS (src/agents/)                                            │
│  ├── sentiment_agent.py -> Batched Gemini Structured Extraction (HK/KR Slang +    │
│  │                         Spam Filter + Stated Position + Crowd Price Targets)   │
│  └── technical_agent.py -> Swing S/R, 60d Volume POC, Classic Pivots, RSI, ATR    │
└────────────────────────────────────────────┬──────────────────────────────────────┘
                                             ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  NODE 3: ZERO-LEAKAGE QUANT MODELING (src/modeling/)                              │
│  ├── features.py   -> Strict UTC Aligner (post_utc <= bar_close_utc) + Panel      │
│  └── predictor.py  -> 5-Fold Expanding Walk-Forward CV (Naive, Price-Only Ridge,  │
│                       Sentiment Ridge, Shallow LightGBM) -> n+1 Log-Return Preds  │
└────────────────────────────────────────────┬──────────────────────────────────────┘
                                             ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  NODE 4: SYNTHESIS & RISK GATING (src/agents/graph.py)                            │
│  ├── Engagement-Weighted Sentiment, Retail Consensus, Social-vs-News Divergence   │
│  ├── ATR-Gated Agent Calls (LONG / SHORT / FLAT) & Crowding Alerts                │
│  └── LLM Institutional Desk Thesis + Timestamped Forecast Logger (JSON)           │
└────────────────────────────────────────────┬──────────────────────────────────────┘
                                             ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  NODE 5: VISUAL REPORTING (src/reporting/build_report.py)                         │
│  └── Interactive Plotly + Jinja2 HTML Dashboard -> reports/index.html (GH Pages)  │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## Repository Structure

```text
cwt-sentiment-agent/
├── .github/workflows/
│   └── deploy-report.yml         # Auto-deploys reports/index.html to GitHub Pages
├── config/
│   └── universe.yaml             # Exchanges, 10 tickers, localized keywords, Apify actors
├── src/
│   ├── schemas.py                # Strict Pydantic v2 contracts across all pipeline nodes
│   ├── ingestion/
│   │   ├── apify_social.py       # Apify Playwright & Cheerio scrapers + UTC date parser
│   │   ├── exa_news.py           # Exa AI semantic news ingestion + deduplication
│   │   └── market_data.py        # yfinance 90d daily & 14d hourly UTC OHLCV loader
│   ├── agents/
│   │   ├── sentiment_agent.py    # Batched Gemini extraction (HK/KR slang) + desk thesis
│   │   ├── technical_agent.py    # Programmatic S/R, Volume POC, RSI(14), ATR(14), VWAP
│   │   └── graph.py              # 5-node stateful LangGraph DAG orchestrator
│   ├── modeling/
│   │   ├── features.py           # Engagement-weighted sentiment & zero-leakage UTC aligner
│   │   └── predictor.py          # Walk-forward CV, n+1 ensemble forecast, live verifier
│   └── reporting/
│       └── build_report.py       # Interactive Plotly + Jinja2 HTML dashboard builder
├── data/
│   ├── raw/                      # Cached Apify, Exa, market, and LLM JSON snapshots
│   ├── processed/                # Generated UTC-aligned Parquet feature panel
│   └── predictions/              # Git-timestamped n+1 forecasts & verified CSV logs
├── reports/
│   └── index.html                # Rendered interactive visual report
├── tests/
│   └── test_no_leakage.py        # Automated pytest guard against look-ahead bias
├── main.py                       # Typer CLI (`run`, `verify-n1`)
├── requirements.txt              # Pinned Python dependencies
└── .env.example                  # Required API key template (no secrets committed)
```

---

## Asset Universe, Apify Actors & Scraped Data Summary

To guarantee full reproducibility without fragile private scrapers, every social collector runs on Apify's **official public actors** with all custom `pageFunction` extraction scripts version-controlled directly in `src/ingestion/apify_social.py`.

| Exchange | Tracked Assets (5 per Exchange) | Verified Apify Sources (10-Day Snapshot) | Official Apify Actor IDs |
| :--- | :--- | :--- | :--- |
| **HKEX (Hang Seng)** | `0700.HK` Tencent, `9988.HK` Alibaba, `3690.HK` Meituan, `1810.HK` Xiaomi, `1211.HK` BYD | **Futu/Moomoo** (`175`), **AAStocks** (`119`), **Telegram** (`13`) | `apify/playwright-scraper`<br>`apify/cheerio-scraper` |
| **KRX (KOSPI)** | `005930.KS` Samsung Electronics, `000660.KS` SK Hynix, `035420.KS` NAVER, `035720.KS` Kakao, `005380.KS` Hyundai Motor | **Daum Finance** (`122`), **Telegram** (`12`) *(+ Naver Finance mobile JSON adapter)* | `apify/playwright-scraper`<br>`apify/cheerio-scraper` |
| **Financial News** | All 10 tickers across HKEX & KRX | **Exa AI** (`80` deduplicated articles with highlights) | Exa API (`exa-py` `search`) |

* **Snapshot Window:** `2026-11-25` to `2026-12-06` UTC (full 10-day lookback)
* **Signal-to-Noise Filtering:** `441` raw scraped social records -> `210` financially relevant posts retained after LLM spam/boilerplate removal; `80/80` Exa news articles scored.

---

## Quantitative Methodology & Feature Engineering

### 1. Engagement-Weighted Sentiment & Behavioral Features
Rather than taking a naive arithmetic mean over raw posts, each relevant post $i$ is weighted by engagement and reach:

$$w_i = 1 + \ln(1 + \text{likes}_i + 2 \cdot \text{reposts}_i + 0.1 \cdot \text{views}_i) + 0.5 \cdot \ln(1 + \text{followers}_i)$$

Aligned to every hourly UTC bar $t$ (strictly enforcing `created_utc <= bar_close_utc`), the feature matrix includes:
* **Social Signals:** 24h engagement-weighted sentiment (`w_sent_24h`), sentiment momentum (`24h - 5d`), sentiment dispersion ($\sigma$ across posts), and mention velocity (24h post burst vs. 5-day average).
* **News & Divergence:** 72h Exa institutional news sentiment (`news_sentiment`) and **Social-vs-News Divergence** (`w_sent_24h - news_sentiment`).
* **Price & Technical Structure:** Lagged log returns (`log_ret_1`, `log_ret_3`), 6-bar realized volatility (`vol_6`), and ATR-normalized distances to nearest Support (`dist_to_s1_atr`) and Resistance (`dist_to_r1_atr`).

### 2. Solving the 10-Day Sample Size Constraint
A 10-calendar-day window contains only ~7 daily closing bars—far too small to train a reliable daily regression model per stock. This pipeline solves the constraint via a **two-resolution quant design**:
1. **90-Day Daily History** computes stable Support/Resistance swings, 60-day Volume Profile POC, RSI(14), and ATR(14).
2. **14-Day Hourly Cross-Sectional Panel (905 rows across 10 assets)** trains regularized models predicting stationary next-bar log-returns $r_{t+1} = \ln(P_{t+1}/P_t)$, then scales the final ensemble forecast into a volatility-clipped next-session price prediction $\hat{P}_{n+1} = P_n e^{\hat{r}_{n+1}}$.

### 3. Out-of-Sample Walk-Forward Ablation (5 Chronological Expanding Folds)
All feature scalers (`StandardScaler`) are fit strictly inside each training fold inside `sklearn.pipeline.Pipeline`.

| Model | RMSE (Log Ret) | MAE | Directional Acc | Spearman IC | Net Sharpe (10 bps/bar) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`naive_random_walk`** *(0% return baseline)* | `0.015614` | `0.009213` | `53.38%` | `0.0000` | `0.00` |
| **`price_only_ridge`** *(Price + S/R only)* | `0.016165` | `0.009994` | `46.62%` | `-0.0110` | `-1.94` |
| **`sentiment_ridge`** *(Price + Social + Exa)* | `0.016576` | `0.010445` | `45.61%` | `-0.0627` | `-4.06` |
| **`sentiment_lgbm`** *(Shallow LightGBM, depth=3)* | `0.016741` | `0.010873` | `46.33%` | `-0.0417` | `-2.70` |

### 4. Honest Quantitative Diagnosis
* **Why Naive Random Walk Leads on Hourly RMSE:** Over a 10-day intraday horizon, microstructure return noise dominates point-level variance, making a zero-return prior difficult to beat on raw RMSE without look-ahead leakage.
* **Contrarian Retail Signal (`IC = -0.0627`):** On retail boards (Moomoo, Daum Finance), sharp sentiment spikes frequently correlate negatively with immediate next-bar returns—consistent with retail chasing near local resistance.
* **Why Naive Per-Bar Sharpe Is Negative:** Trading every single hourly bar pays ~60 bps/day in simulated fees (`10 bps/bar`). This directly motivates the **Synthesis Agent's ATR-Gated Positioning**, which outputs `LONG` or `SHORT` only when $\vert{}\hat{r}_{n+1}\vert{} > \max(0.40\%, 0.25 \times \text{ATR}_{\%})$ and defaults to `FLAT` in noisy regimes.

---

## Quick Start & Reproduction

### 1. Clone & Set Up Environment
```bash
git clone [https://github.com/Sibam-Paul/cwt-sentiment-agent.git](https://github.com/Sibam-Paul/cwt-sentiment-agent.git)
cd cwt-sentiment-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Fast Offline Reproduction (Uses Cached 10-Day Snapshots — 0 API Credits)
```bash
python main.py run --use-cache
```
Preview the generated dashboard locally:
```bash
python -m http.server 8000 --directory reports
# Open http://localhost:8000
```

### 3. Live End-to-End Pipeline Execution (Fresh Apify + Exa + Gemini Run)
```bash
cp .env.example .env
# Populate APIFY_TOKEN, EXA_API_KEY, and GEMINI_API_KEY in .env
python main.py run
```

### 4. Run Automated Leakage Guard (`pytest`)
```bash
PYTHONPATH=. pytest -v
```

### 5. Reconcile Locked $n+1$ Forecast Against Actual Market Closes
```bash
python main.py verify-n1 data/predictions/forecast_2026-12-06.json
```

---

## Live Out-of-Sample $n+1$ Verification Log

Predictions are locked via git commit prior to the next trading session open and scored programmatically against real HKEX (`16:00 HKT`) and KRX (`15:30 KST`) closing prints using `main.py verify-n1`.

* **Locked Pre-Session Forecast:** `data/predictions/forecast_2026-12-06.json` *(committed pre-market before Mon Dec 7 open)*
* **Verified Reconciliation File:** `data/predictions/forecast_2026-12-06_verified.csv` *(populated after Mon Dec 7 market close)*
* **Live Directional Hit Rate:** `Pending Mon Dec 7 Close` | **Mean Absolute % Error:** `Pending Mon Dec 7 Close`

---

## Security Hygiene & Production Roadmap

* **Zero Secrets in Git:** `.env` is excluded via `.gitignore`; only `.env.example` and sanitized raw public snapshots are committed.
* **Next-Stage Production Enhancements:**
  1. Expand historical social ingestion to **60–90 days** via scheduled daily GitHub Actions cron runs to unlock genuine daily-bar cross-sectional alpha.
  2. Test an explicit **contrarian fade factor** (inverting extreme retail euphoria z-scores near technical resistance $R_1$).
  3. Add residential proxy rotation for Cloudflare-protected Hong Kong forums (LIHKG) and Korean KakaoTalk/Blind feeds.