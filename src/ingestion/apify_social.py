import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from apify_client import ApifyClient
from src.schemas import SocialPost


NAVER_JSON_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { request, json, body } = context;
    let data = json;
    if (!data && body) {
        try { data = JSON.parse(body.toString('utf-8')); } catch (e) { return []; }
    }
    const list = Array.isArray(data) ? data : (data && (data.posts || data.list || data.data || [])) || [];
    return list.map((item) => {
        const title = (item.title || '').trim();
        const contents = (item.contents || item.content || '').replace(/<[^>]+>/g, ' ').trim();
        const text = contents ? `${title} - ${contents}` : title;
        return {
            source: 'naver_finance',
            ticker: request.userData.ticker,
            exchange: 'KRX',
            raw_time: item.date || item.writtenAt || item.createdAt || '',
            text: text.slice(0, 800),
            views: Number(item.readCount || item.viewCount || 0),
            likes: Number(item.goodCount || item.recommCount || 0),
            reposts: Number(item.badCount || 0),
            author_followers: 0,
            url: `https://m.stock.naver.com/domestic/stock/${request.userData.code}/discussion/${item.discussionId || ''}`,
        };
    });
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

MOOMOO_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request } = context;
    await page.waitForTimeout(3500);
    await page.evaluate(() => window.scrollBy(0, 1200));
    await page.waitForTimeout(1500);
    const items = await page.evaluate(() => {
        const out = [];
        const seen = new Set();
        const candidates = document.querySelectorAll('article, [class*="feed"], [class*="post"], [class*="comment"], [class*="topic"], li');
        candidates.forEach((el) => {
            const raw = (el.innerText || '').trim();
            if (raw.length < 20 || raw.length > 900) return;
            const lines = raw.split('\\n').map((l) => l.trim()).filter(Boolean);
            if (lines.length === 0) return;
            const key = lines.join(' ').slice(0, 70);
            if (seen.has(key)) return;
            seen.add(key);
            const timeLine = lines.find((l) => /(\\d+[mhd]\\s*ago|\\d{2}\\/\\d{2}|\\d{4}-\\d{2}-\\d{2}|Yesterday|Today|Nov|Dec)/i.test(l)) || '';
            out.push({
                text: lines.join(' ').slice(0, 600),
                raw_time: timeLine,
            });
        });
        return out.slice(0, 35);
    });
    return items.map((it) => ({
        source: 'moomoo',
        exchange: 'HKEX',
        ticker: request.userData.ticker,
        raw_time: it.raw_time,
        text: it.text,
        views: 0,
        likes: 0,
        reposts: 0,
        author_followers: 0,
        url: request.url,
    }));
}
"""

AASTOCKS_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request } = context;
    await page.waitForTimeout(2500);
    const items = await page.evaluate(() => {
        const out = [];
        const seen = new Set();
        document.querySelectorAll('div, tr, li').forEach((container) => {
            const a = container.querySelector('a[href*="news"], a[href*="comment"], a[href*="aafn"]');
            if (!a) return;
            const text = (a.innerText || '').trim();
            if (text.length < 10 || seen.has(text)) return;
            const fullText = (container.innerText || '');
            const m = fullText.match(/(\\d{4}\\/\\d{2}\\/\\d{2}\\s+\\d{2}:\\d{2}|\\d{2}\\/\\d{2}\\s+\\d{2}:\\d{2})/);
            if (fullText.length > 600) return;
            seen.add(text);
            const href = a.getAttribute('href') || '';
            out.push({
                text,
                raw_time: m ? m[1] : '',
                url: href.startsWith('http') ? href : `https://www.aastocks.com${href}`,
            });
        });
        return out.slice(0, 40);
    });
    return items.map((it) => ({
        source: 'aastocks',
        exchange: 'HKEX',
        ticker: request.userData.ticker,
        raw_time: it.raw_time,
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
        const seen = new Set();
        document.querySelectorAll('tr, li, div').forEach((container) => {
            const a = container.querySelector('a[href*="talks"], a[href*="board"]');
            if (!a) return;
            const text = (a.innerText || '').trim();
            if (text.length < 6 || text.length > 200 || seen.has(text)) return;
            const full = container.innerText || '';
            if (full.length > 500) return;
            seen.add(text);
            const m = full.match(/(\\d{4}[.\\-]\\d{2}[.\\-]\\d{2}\\s*\\d{2}:\\d{2}|\\d{2}[.\\-]\\d{2}\\s+\\d{2}:\\d{2}|\\d{2}:\\d{2})/);
            const href = a.getAttribute('href') || request.url;
            out.push({ text, raw_time: m ? m[1] : '', url: href });
        });
        return out.slice(0, 40);
    });
    return items.map((it) => ({
        source: 'daum_finance',
        exchange: 'KRX',
        ticker: request.userData.ticker,
        raw_time: it.raw_time,
        text: it.text,
        views: 0,
        likes: 0,
        reposts: 0,
        author_followers: 0,
        url: it.url,
    }));
}
"""


def _dataset_id(run) -> str:
    return run.default_dataset_id if hasattr(run, "default_dataset_id") else run["defaultDatasetId"]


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
    s = str(raw_time).strip()
    tz = ZoneInfo(tz_name)

    # ISO-8601
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        pass

    # Relative time ("3h ago", "25m ago", "2d ago", "Yesterday")
    m = re.search(r"(\d+)\s*([mhd])\s*ago", s, re.IGNORECASE)
    if m:
        val, unit = int(m.group(1)), m.group(2).lower()
        delta = {"m": timedelta(minutes=val), "h": timedelta(hours=val), "d": timedelta(days=val)}[unit]
        return now_utc - delta
    if "yesterday" in s.lower():
        return now_utc - timedelta(days=1)

    # Common HK/KR date formats
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y.%m.%d %H:%M",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d",
        "%Y.%m.%d",
        "%Y/%m/%d",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=tz).astimezone(timezone.utc)
        except Exception:
            continue

    # Year-less formats ("12/04 14:20", "12.04 14:20", "12/04")
    for fmt in ("%m/%d %H:%M", "%m.%d %H:%M", "%m-%d %H:%M", "%m/%d"):
        try:
            dt = datetime.strptime(s, fmt).replace(year=now_utc.year)
            return dt.replace(tzinfo=tz).astimezone(timezone.utc)
        except Exception:
            continue

    # Time-only format ("14:22" -> today local time)
    if re.fullmatch(r"\d{2}:\d{2}", s):
        local_now = now_utc.astimezone(tz)
        hh, mm = map(int, s.split(":"))
        return local_now.replace(hour=hh, minute=mm, second=0, microsecond=0).astimezone(timezone.utc)

    return now_utc


def _match_tickers(text: str, assets: list[dict]) -> list[str]:
    lower = text.lower()
    return [a["ticker"] for a in assets if any(kw.lower() in lower for kw in a["keywords"])]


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
        pid = hashlib.md5(f"{source}:{ticker}:{text[:80]}".encode()).hexdigest()[:14]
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

    # 1. KRX Source 1: Naver Finance Mobile JSON API (Cheerio Scraper)
    print("[INFO] Apify Cheerio -> Naver Finance JSON API (KRX)...")
    naver_urls = [
        {
            "url": f"https://m.stock.naver.com/api/discuss/localStock/{asset['code']}?rsno=0&size=40",
            "userData": {"ticker": asset["ticker"], "code": asset["code"]},
        }
        for asset in universe["exchanges"]["KRX"]["assets"]
    ]
    try:
        run = client.actor(cheerio_actor).call(
            run_input={
                "startUrls": naver_urls,
                "pageFunction": NAVER_JSON_PAGE_FUNCTION,
                "additionalMimeTypes": ["application/json"],
                "maxRequestsPerCrawl": len(naver_urls),
                "proxyConfiguration": {"useApifyProxy": True},
            }
        )
        for item in client.dataset(_dataset_id(run)).iterate_items():
            dt = _parse_utc(item.get("raw_time", ""), "Asia/Seoul")
            _add_post("KRX", item["ticker"], "naver_finance", dt, item)
    except Exception as e:
        print(f"[WARN] Naver Finance scrape error: {e}")

    # 2. KRX Source 2: Daum Finance Stock Forums (Playwright Scraper)
    print("[INFO] Apify Playwright -> Daum Finance (KRX)...")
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
        for item in client.dataset(_dataset_id(run)).iterate_items():
            dt = _parse_utc(item.get("raw_time", ""), "Asia/Seoul")
            _add_post("KRX", item["ticker"], "daum_finance", dt, item)
    except Exception as e:
        print(f"[WARN] Daum Finance scrape error: {e}")

    # 3. HKEX Source 1: AAStocks (Playwright Scraper)
    print("[INFO] Apify Playwright -> AAStocks (HKEX)...")
    aa_urls = [
        {"url": f"https://www.aastocks.com/en/stocks/analysis/stock-aafn/{asset['code']}/0/all/1", "userData": {"ticker": asset["ticker"]}}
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
        for item in client.dataset(_dataset_id(run)).iterate_items():
            dt = _parse_utc(item.get("raw_time", ""), "Asia/Hong_Kong")
            _add_post("HKEX", item["ticker"], "aastocks", dt, item)
    except Exception as e:
        print(f"[WARN] AAStocks scrape error: {e}")

    # 4. HKEX Source 2: Futu / Moomoo Community (Playwright Scraper)
    print("[INFO] Apify Playwright -> Futu / Moomoo Community (HKEX)...")
    moomoo_urls = [
        {"url": f"https://www.moomoo.com/stock/{asset['code']}-HK/community", "userData": {"ticker": asset["ticker"]}}
        for asset in universe["exchanges"]["HKEX"]["assets"]
    ]
    try:
        run = client.actor(playwright_actor).call(
            run_input={
                "startUrls": moomoo_urls,
                "pageFunction": MOOMOO_PAGE_FUNCTION,
                "maxRequestsPerCrawl": len(moomoo_urls),
                "proxyConfiguration": {"useApifyProxy": True},
            }
        )
        for item in client.dataset(_dataset_id(run)).iterate_items():
            dt = _parse_utc(item.get("raw_time", ""), "Asia/Hong_Kong")
            _add_post("HKEX", item["ticker"], "moomoo", dt, item)
    except Exception as e:
        print(f"[WARN] Moomoo scrape error: {e}")

    # 5. Bonus Cross-Exchange Source: Public Telegram Channels via t.me/s/ (Cheerio Scraper)
    print("[INFO] Apify Cheerio -> Public Telegram Channels (HKEX & KRX)...")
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
            for item in client.dataset(_dataset_id(run)).iterate_items():
                ex_name = item["exchange"]
                dt = _parse_utc(item.get("raw_time", ""), universe["exchanges"][ex_name]["timezone"])
                for tk in _match_tickers(item.get("text", ""), universe["exchanges"][ex_name]["assets"]):
                    _add_post(ex_name, tk, "telegram", dt, item)
        except Exception as e:
            print(f"[WARN] Telegram scrape error: {e}")

    cache_file.write_text(
        json.dumps([p.model_dump(mode="json") for p in posts], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return posts