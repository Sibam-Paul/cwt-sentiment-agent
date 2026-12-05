import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from exa_py import Exa
from src.schemas import NewsArticle


def fetch_exa_news(universe: dict, out_dir: Path, use_cache: bool = False) -> list[NewsArticle]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "exa_news.json"

    if use_cache and cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        return [NewsArticle(**item) for item in raw]

    api_key = os.getenv("EXA_API_KEY")
    if not api_key:
        raise ValueError("EXA_API_KEY is missing in .env")

    exa = Exa(api_key=api_key)
    start_date = (datetime.now(timezone.utc) - timedelta(days=universe["lookback_days"])).strftime("%Y-%m-%d")
    articles: list[NewsArticle] = []
    seen_urls: set[str] = set()

    for ex_name, ex_cfg in universe["exchanges"].items():
        for asset in ex_cfg["assets"]:
            ticker = asset["ticker"]
            query = f"{asset['name']} ({ticker}) stock price earnings analyst news"
            try:
                res = exa.search(
                    query,
                    type="auto",
                    num_results=8,
                    start_published_date=start_date,
                    contents={"highlights": True},
                )
            except Exception as e:
                print(f"[WARN] Exa search failed for {ticker}: {e}")
                continue

            for item in res.results:
                url = getattr(item, "url", "") or ""
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)

                pub_raw = getattr(item, "published_date", None)
                try:
                    pub_dt = (
                        datetime.fromisoformat(pub_raw.replace("Z", "+00:00")).astimezone(timezone.utc)
                        if pub_raw
                        else datetime.now(timezone.utc)
                    )
                except Exception:
                    pub_dt = datetime.now(timezone.utc)

                highlights = getattr(item, "highlights", None) or []
                snippet = " ".join(highlights) if highlights else (getattr(item, "text", "") or "")[:600]
                title = getattr(item, "title", None) or url

                aid = hashlib.md5(f"{ticker}:{url}".encode()).hexdigest()[:12]
                articles.append(
                    NewsArticle(
                        article_id=aid,
                        exchange=ex_name,
                        ticker=ticker,
                        title=title,
                        published_utc=pub_dt,
                        snippet=snippet.strip(),
                        url=url,
                        source_domain=urlparse(url).netloc,
                    )
                )

    cache_file.write_text(
        json.dumps([a.model_dump(mode="json") for a in articles], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return articles