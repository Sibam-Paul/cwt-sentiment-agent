import json
import os
import time
from pathlib import Path

from google import genai
from google.genai import types
from src.schemas import (
    BatchNewsSentiment,
    BatchPostSentiment,
    NewsArticle,
    NewsSentiment,
    PostSentiment,
    SocialPost,
)

SLANG_SYSTEM_PROMPT = """
You are a senior quantitative NLP analyst specializing in Hong Kong (HKEX) and South Korean (KRX) retail equity forums.
Interpret multilingual trader slang accurately before assigning sentiment_score (-1.0 very bearish to +1.0 very bullish):
- HK Cantonese slang: 插水 (crash / bearish), 接火棒 (catching a falling knife / bearish), 蟹貨 (trapped overhead supply / bearish), 燈神 (contrarian jinx / mark sarcasm_detected=true), 爆升 or 開車 (mooning / bullish), 撈底 (buying the dip / stated_position=long), 止蝕 (stop-loss / stated_position=exited).
- KR KRX slang: 떡상 (mooning / bullish), 떡락 (crashing / bearish), 물렸다 (stuck bagholding / stated_position=long with bearish sentiment), 존버 (diamond hands / stated_position=long), 개미털기 (retail shakeout / bullish contrarian), 상한가 (upper limit / bullish), 손절 (stop-loss / stated_position=exited), 관망 (sidelines / stated_position=watching).
Rules:
1. Return one item per input post_id, preserving the exact post_id string.
2. Mark ads, navigation links, UI boilerplate, or off-topic spam as is_relevant_financial=false.
3. Extract explicit numeric price targets into mentioned_price_targets only when clearly stated as a stock price target.
"""


def _get_client() -> tuple[genai.Client, str]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing in .env")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return genai.Client(api_key=api_key), model


def analyze_social_posts(
    posts: list[SocialPost],
    cache_path: Path,
    use_cache: bool = False,
    batch_size: int = 25,
) -> dict[str, PostSentiment]:
    if use_cache and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {k: PostSentiment(**v) for k, v in raw.items()}

    client, model = _get_client()
    results: dict[str, PostSentiment] = {}

    # Resume partial cache if a prior run was interrupted
    if cache_path.exists():
        try:
            existing = json.loads(cache_path.read_text(encoding="utf-8"))
            results = {k: PostSentiment(**v) for k, v in existing.items()}
        except Exception:
            results = {}

    pending = [p for p in posts if p.post_id not in results]
    total_batches = (len(pending) + batch_size - 1) // batch_size

    for b_idx, i in enumerate(range(0, len(pending), batch_size), start=1):
        batch = pending[i : i + batch_size]
        payload = [
            {"post_id": p.post_id, "ticker": p.ticker, "source": p.source, "text": p.text[:400]}
            for p in batch
        ]
        prompt = (
            f"Analyze these {len(batch)} retail finance posts and return strict structured JSON "
            f"matching every post_id:\n{json.dumps(payload, ensure_ascii=False)}"
        )

        print(f"[INFO] Gemini Social Agent -> batch {b_idx}/{total_batches} ({len(batch)} posts)...")
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SLANG_SYSTEM_PROMPT,
                        temperature=0.1,
                        response_mime_type="application/json",
                        response_schema=BatchPostSentiment,
                    ),
                )
                parsed = BatchPostSentiment.model_validate_json(resp.text)
                for item in parsed.items:
                    results[item.post_id] = item
                break
            except Exception as e:
                wait = 4 * (attempt + 1)
                if attempt == 3:
                    print(f"[WARN] Social batch {b_idx} failed after retries: {e}")
                else:
                    print(f"[WARN] Batch {b_idx} retry {attempt + 1} in {wait}s: {e}")
                    time.sleep(wait)

        # Save checkpoint after each batch and throttle politely for free-tier RPM
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({k: v.model_dump() for k, v in results.items()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if b_idx < total_batches:
            time.sleep(1.5)

    return results


def analyze_news_articles(
    articles: list[NewsArticle],
    cache_path: Path,
    use_cache: bool = False,
    batch_size: int = 20,
) -> dict[str, NewsSentiment]:
    if use_cache and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {k: NewsSentiment(**v) for k, v in raw.items()}

    client, model = _get_client()
    results: dict[str, NewsSentiment] = {}

    if cache_path.exists():
        try:
            existing = json.loads(cache_path.read_text(encoding="utf-8"))
            results = {k: NewsSentiment(**v) for k, v in existing.items()}
        except Exception:
            results = {}

    pending = [a for a in articles if a.article_id not in results]
    total_batches = (len(pending) + batch_size - 1) // batch_size

    for b_idx, i in enumerate(range(0, len(pending), batch_size), start=1):
        batch = pending[i : i + batch_size]
        payload = [
            {"article_id": a.article_id, "ticker": a.ticker, "title": a.title, "snippet": a.snippet[:400]}
            for a in batch
        ]
        prompt = (
            f"Score institutional news sentiment (-1.0 to +1.0), classify catalyst_type, and write a "
            f"1-sentence summary for each article_id:\n{json.dumps(payload, ensure_ascii=False)}"
        )

        print(f"[INFO] Gemini News Agent -> batch {b_idx}/{total_batches} ({len(batch)} articles)...")
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                        response_schema=BatchNewsSentiment,
                    ),
                )
                parsed = BatchNewsSentiment.model_validate_json(resp.text)
                for item in parsed.items:
                    results[item.article_id] = item
                break
            except Exception as e:
                wait = 4 * (attempt + 1)
                if attempt == 3:
                    print(f"[WARN] News batch {b_idx} failed after retries: {e}")
                else:
                    print(f"[WARN] News batch {b_idx} retry {attempt + 1} in {wait}s: {e}")
                    time.sleep(wait)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({k: v.model_dump() for k, v in results.items()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if b_idx < total_batches:
            time.sleep(1.5)

    return results


def generate_ticker_thesis(summary_dict: dict) -> str:
    try:
        client, model = _get_client()
        prompt = (
            "Write a crisp 2-sentence institutional trading desk brief explaining the retail social sentiment, "
            "Exa news divergence, key technical S/R level, and why the agent chose its position. Use exact numbers.\n"
            f"DATA: {json.dumps(summary_dict, ensure_ascii=False)}"
        )
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        return (resp.text or "").strip()
    except Exception:
        return (
            f"Model projects {summary_dict['predicted_return_n1'] * 100:+.2f}% next-session move "
            f"with {summary_dict['direction']} retail flow and {summary_dict['agent_position']} stance."
        )