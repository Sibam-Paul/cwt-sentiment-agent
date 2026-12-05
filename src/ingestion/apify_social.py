import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from apify_client import ApifyClient
from src.schemas import SocialPost


NAVER_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { $, request } = context;
    const rows = [];
    $('table.type2 tbody tr').each((_, el) => {
        const titleEl = $(el).find('td.title a');
        if (!titleEl.length) return;
        const dateStr = $(el).find('td:nth-child(1) span').text().trim();
        const title = titleEl.attr('title') || titleEl.text().trim();
        const href = titleEl.attr('href') || '';
        const views = parseInt($(el).find('td:nth-child(4) span').text().replace(/,/g, ''), 10) || 0;
        const likes = parseInt($(el).find('td:nth-child(5) strong').text().replace(/,/g, ''), 10) || 0;
        const dislikes = parseInt($(el).find('td:nth-child(6) strong').text().replace(/,/g, ''), 10) || 0;
        rows.push({
            source: 'naver_finance',
            ticker: request.userData.ticker,
            exchange: 'KRX',
            raw_time: dateStr,
            text: title,
            views,
            likes,
            reposts: dislikes,
            author_followers: 0,
            url: href.startsWith('http') ? href : `https://finance.naver.com${href}`,
        });
    });
    return rows;
}
"""

TELEGRAM_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { $, request } = context;
    const rows = [];
    $('.tgme_widget_message_wrap').each((_, el) => {
        const text = $(el).find('.tgme_widget_message_text').text().trim();
        const timeIso = $(el).find('time.time').attr('datetime') || '';
        const viewsText = $(el).find('.tgme_widget_message_views').text().trim();
        const link = $(el).find('a.tgme_widget_message_date').attr('href') || request.url;
        if (!text) return;
        rows.push({
            source: 'telegram',
            exchange: request.userData.exchange,
            raw_time: timeIso,
            text,
            views_raw: viewsText,
            likes: 0,
            reposts: 0,
            author_followers: 0,
            url: link,
        });
    });
    return rows;
}
"""

LIHKG_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request } = context;
    await page.waitForTimeout(3000);
    const items = await page.evaluate(() => {
        const out = [];
        document.querySelectorAll('a[href*="/thread/"]').forEach((a) => {
            const text = (a.innerText || '').trim();
            if (text.length < 4) return;
            const href = a.getAttribute('href') || '';
            out.push({
                text,
                url: href.startsWith('http') ? href : `https://lihkg.com${href}`,
            });
        });
        return out.slice(0, 60);
    });
    return items.map((it) => ({
        source: 'lihkg',
        exchange: 'HKEX',
        ticker: request.userData.ticker || '',
        raw_time: new Date().toISOString(),
        text: it.text,
        views: 0,
        likes: 0,
        reposts: 0,
        author_followers: 0,
        url: it.url,
    }));
}
"""

AASTOCKS_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request } = context;
    await page.waitForTimeout(2500);
    const items = await page.evaluate(() => {
        const out = [];
        document.querySelectorAll('a').forEach((a) => {
            const text = (a.innerText || '').trim();
            const href = a.getAttribute('href') || '';
            if (text.length > 8 && (href.includes('news') || href.includes('comment') || href.includes('forum'))) {
                out.push({ text, url: href.startsWith('http') ? href : `https://www.aastocks.com${href}` });
            }
        });
        return out.slice(0, 40);
    });
    return items.map((it) => ({
        source: 'aastocks',
        exchange: 'HKEX',
        ticker: request.userData.ticker,
        raw_time: new Date().toISOString(),
        text: it.text,
        views: 0,
        likes: 0,
        reposts: 0,
        author_followers: 0,
        url: it.url,
    }));
}
"""

DAUM_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request } = context;
    await page.waitForTimeout(2500);
    const items = await page.evaluate(() => {
        const out = [];
        document.querySelectorAll('a, p, span').forEach((el) => {
            const text = (el.innerText || '').trim();
            const href = el.getAttribute && el.getAttribute('href') ? el.getAttribute('href') : '';
            if (text.length > 8 && text.length < 180 && (href.includes('talks') || href.includes('board'))) {
                out.push({ text, url: href });
            }
        });
        return out.slice(0, 50);
    });
    return items.map((it) => ({
        source: 'daum_finance',
        exchange: 'KRX',
        ticker: request.userData.ticker,
        raw_time: new Date().toISOString(),
        text: it.text,
        views: 0,
        likes: 0,
        reposts: 0,
        author_followers: 0,
        url: it.url || request.url,
    }));
}
"""


def _parse_views(raw: str) -> int:
    if not raw:
        return 0
    s = raw.strip().upper().replace(",", "")
    m = re.match(r"([\d.]+)([KM]?)", s)
    if not m:
        return 0
    val = float(m.group(1))
    mult = {"": 1, "K": 1_000, "M": 1_000_000}[m.group(2)]
    return int(val * mult)


def _parse_utc(raw_time: str, tz_name: str) -> datetime:
    now_utc = datetime.now(timezone.utc)
    if not raw_time:
        return now_utc
    try:
        return datetime.fromisoformat(raw_time.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        pass
    try:
        dt = datetime.strptime(raw_time.strip(), "%Y.%m.%d %H:%M")
        return dt.replace(tzinfo=ZoneInfo(tz_name)).astimezone(timezone.utc)
    except Exception:
        return now_utc


def _match_tickers(text: str, assets: list[dict]) -> list[str]:
    lower = text.lower()
    matched = []
    for asset in assets:
        if any(kw.lower() in lower for kw in asset["keywords"]):
            matched.append(asset["ticker"])
    return matched




def fetch_apify_social(universe: dict, out_dir: Path, use_cache: bool = False) -> list[SocialPost]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "apify_social.json"

    if use_cache and cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        return [SocialPost(**item) for item in raw]

    token = os.getenv("APIFY_TOKEN")
    if not token:
        raise ValueError("APIFY_TOKEN is missing in .env")

    client = ApifyClient(token)
    cheerio_actor = universe["apify_actors"]["cheerio"]
    playwright_actor = universe["apify_actors"]["playwright"]
    cutoff = datetime.now(timezone.utc) - timedelta(days=universe["lookback_days"])

    posts: list[SocialPost] = []
    seen_ids: set[str] = set()

    def _add_post(exchange: str, ticker: str, source: str, created: datetime, item: dict):
        if created < cutoff:
            return
        text = (item.get("text") or "").strip()
        if len(text) < 4:
            return
        pid = hashlib.md5(f"{source}:{ticker}:{text[:80]}:{created.isoformat()}".encode()).hexdigest()[:14]
        if pid in seen_ids:
            return
        seen_ids.add(pid)
        views = item.get("views", 0) or _parse_views(item.get("views_raw", ""))
        posts.append(
            SocialPost(
                post_id=pid,
                exchange=exchange,
                ticker=ticker,
                source=source,
                created_utc=created,
                text=text[:1000],
                likes=int(item.get("likes", 0) or 0),
                reposts=int(item.get("reposts", 0) or 0),
                views=int(views),
                author_followers=int(item.get("author_followers", 0) or 0),
                url=item.get("url", ""),
            )
        )

    # 1. KRX Source 1: Naver Finance (Cheerio Scraper — pages 1-3 per ticker)
    print("[INFO] Running Apify Cheerio Scraper -> Naver Finance (KRX)...")
    naver_urls = []
    for asset in universe["exchanges"]["KRX"]["assets"]:
        for page in range(1, 4):
            naver_urls.append({
                "url": f"https://finance.naver.com/item/board.naver?code={asset['code']}&page={page}",
                "userData": {"ticker": asset["ticker"]},
            })
    try:
        run = client.actor(cheerio_actor).call(
            run_input={
                "startUrls": naver_urls,
                "pageFunction": NAVER_PAGE_FUNCTION,
                "maxRequestsPerCrawl": len(naver_urls),
                "proxyConfiguration": {"useApifyProxy": True},
            }
        )
        for item in client.dataset(run).iterate_items():
            dt = _parse_utc(item.get("raw_time", ""), "Asia/Seoul")
            _add_post("KRX", item["ticker"], "naver_finance", dt, item)
    except Exception as e:
        print(f"[WARN] Naver Finance scrape error: {e}")

    # 2. HKEX & KRX Source: Public Telegram Channels via t.me/s/ (Cheerio Scraper)
    print("[INFO] Running Apify Cheerio Scraper -> Telegram Channels (HKEX & KRX)...")
    tg_urls = []
    for ex_name in ("HKEX", "KRX"):
        for ch in universe["exchanges"][ex_name].get("telegram_channels", []):
            tg_urls.append({"url": f"https://t.me/s/{ch}", "userData": {"exchange": ex_name}})
    if tg_urls:
        try:
            run = client.actor(cheerio_actor).call(
                run_input={
                    "startUrls": tg_urls,
                    "pageFunction": TELEGRAM_PAGE_FUNCTION,
                    "maxRequestsPerCrawl": len(tg_urls),
                    "proxyConfiguration": {"useApifyProxy": True},
                }
            )
            for item in client.dataset(run["defaultDatasetId"]).iterate_items():
                ex_name = item["exchange"]
                dt = _parse_utc(item.get("raw_time", ""), universe["exchanges"][ex_name]["timezone"])
                for tk in _match_tickers(item.get("text", ""), universe["exchanges"][ex_name]["assets"]):
                    _add_post(ex_name, tk, "telegram", dt, item)
        except Exception as e:
            print(f"[WARN] Telegram scrape error: {e}")

    # 3. HKEX Source 1: LIHKG Finance Channel (Playwright Scraper)
    print("[INFO] Running Apify Playwright Scraper -> LIHKG (HKEX)...")
    lihkg_urls = [{"url": "https://lihkg.com/category/15", "userData": {"ticker": ""}}]
    for asset in universe["exchanges"]["HKEX"]["assets"]:
        kw = asset["keywords"][-1]
        lihkg_urls.append({"url": f"https://lihkg.com/search?q={kw}", "userData": {"ticker": asset["ticker"]}})
    try:
        run = client.actor(playwright_actor).call(
            run_input={
                "startUrls": lihkg_urls,
                "pageFunction": LIHKG_PAGE_FUNCTION,
                "maxRequestsPerCrawl": len(lihkg_urls),
                "proxyConfiguration": {"useApifyProxy": True},
            }
        )
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            dt = _parse_utc(item.get("raw_time", ""), "Asia/Hong_Kong")
            matched = (
                [item["ticker"]]
                if item.get("ticker")
                else _match_tickers(item.get("text", ""), universe["exchanges"]["HKEX"]["assets"])
            )
            for tk in matched:
                _add_post("HKEX", tk, "lihkg", dt, item)
    except Exception as e:
        print(f"[WARN] LIHKG scrape error: {e}")

    # 4. HKEX Source 2: AAStocks Quote/Discussion Pages (Playwright Scraper)
    print("[INFO] Running Apify Playwright Scraper -> AAStocks (HKEX)...")
    aa_urls = [
        {"url": f"http://www.aastocks.com/en/stocks/analysis/stock-aafn/{asset['code']}/0/all/1", "userData": {"ticker": asset["ticker"]}}
        for asset in universe["exchanges"]["HKEX"]["assets"]
    ]
    try:
        run = client.actor(playwright_actor).call(
            run_input={
                "startUrls": aa_urls,
                "pageFunction": AASTOCKS_PAGE_FUNCTION,
                "maxRequestsPerCrawl": len(aa_urls),
                "proxyConfiguration": {"useApifyProxy": True},
            }
        )
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            dt = _parse_utc(item.get("raw_time", ""), "Asia/Hong_Kong")
            _add_post("HKEX", item["ticker"], "aastocks", dt, item)
    except Exception as e:
        print(f"[WARN] AAStocks scrape error: {e}")

    # 5. KRX Source 2: Daum Finance Stock Forums (Playwright Scraper)
    print("[INFO] Running Apify Playwright Scraper -> Daum Finance (KRX)...")
    daum_urls = [
        {"url": f"https://finance.daum.net/quotes/A{asset['code']}#talks", "userData": {"ticker": asset["ticker"]}}
        for asset in universe["exchanges"]["KRX"]["assets"]
    ]
    try:
        run = client.actor(playwright_actor).call(
            run_input={
                "startUrls": daum_urls,
                "pageFunction": DAUM_PAGE_FUNCTION,
                "maxRequestsPerCrawl": len(daum_urls),
                "proxyConfiguration": {"useApifyProxy": True},
            }
        )
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            dt = _parse_utc(item.get("raw_time", ""), "Asia/Seoul")
            _add_post("KRX", item["ticker"], "daum_finance", dt, item)
    except Exception as e:
        print(f"[WARN] Daum Finance scrape error: {e}")

    cache_file.write_text(
        json.dumps([p.model_dump(mode="json") for p in posts], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return posts