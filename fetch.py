import html
import json
import os
import re
import time
from datetime import datetime, timezone, timedelta
from urllib.parse import quote

import feedparser
import requests
import trafilatura
from googlenewsdecoder import gnewsdecoder
from google import genai
from google.genai import types

TW_TZ = timezone(timedelta(hours=8))
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    )
}

# 高查詢次數優先（Flash-Lite 免費層高配額模型），依序自動備援
MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]
TRANSLATE_INTERVAL_SEC = 4.5  # 控制每分鐘請求頻率，避免觸發 429 限流
MAX_NEW_TRANSLATIONS_PER_RUN = 15  # 單次排程最多翻譯篇數保護


def build_feed_url(cfg: dict) -> str:
    feed_type = cfg.get("type", "rss")
    if feed_type == "gnews_tw":
        q = quote(f"site:{cfg['domain']} when:2d")
        return f"https://news.google.com/rss/search?q={q}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    if feed_type == "gnews_en":
        q = quote(f"site:{cfg['domain']} when:2d")
        return f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    return cfg["url"]


def clean_html_text(raw: str) -> str:
    text = re.sub(r"<[^>]+>", "", raw or "")
    return html.unescape(text).strip()


def load_cache(path: str = "news.json") -> tuple[dict, list]:
    if not os.path.exists(path):
        return {}, []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("articles", [])
        return {item["id"]: item for item in items if "id" in item}, items
    except Exception:
        return {}, []


def resolve_url(url: str) -> str:
    if "news.google.com" not in url:
        return url
    try:
        res = gnewsdecoder(url, interval=1)
        if res.get("success") and res.get("decoded_url"):
            return res["decoded_url"]
    except Exception as e:
        print(f"  [Google News 解碼失敗] {e}")
    return url


def extract_article(url: str) -> str:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            # 傳入原始 bytes，讓 trafilatura 自動判斷編碼（UTF-8 / Big5）
            text = trafilatura.extract(
                resp.content,
                include_comments=False,
                include_tables=False,
                favor_precision=True,
            )
            if text and len(text.strip()) > 60:
                return text.strip()
    except Exception as e:
        print(f"  [擷取內文失敗] {url[:60]} -> {e}")
    return ""


def parse_json_response(raw_text: str) -> dict:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def translate_with_gemini(client, title: str, content: str) -> tuple[dict | None, str]:
    prompt = f"""你是專業的台灣新聞編譯編輯。請將以下外文新聞翻譯成自然、道地的台灣繁體中文，並整理 3 點核心重點摘要。

請嚴格以 JSON 格式回傳，包含以下三個欄位：
- "title_zh": 繁體中文新聞標題
- "summary": 包含 3 個重點字串的陣列（每點 35 字以內）
- "content_zh": 完整翻譯後的繁體中文新聞內文（保留適當分段，不要遺漏主要事實）

原文標題：
{title}

原文內文：
{content[:6000]}
"""
    for model_name in MODEL_CANDIDATES:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.2,
                    ),
                )
                data = parse_json_response(resp.text)
                if data.get("title_zh") and data.get("content_zh"):
                    return {
                        "title_zh": data["title_zh"].strip(),
                        "summary": data.get("summary", [])[:3],
                        "content_zh": data["content_zh"].strip(),
                    }, model_name
            except Exception as e:
                err_str = str(e)
                print(f"  [AI 翻譯嘗試失敗] model={model_name} attempt={attempt + 1}: {err_str[:120]}")
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    time.sleep(10)
                else:
                    # 404 或模型不支援時，直接切換下一個備援模型
                    break
    return None, ""


def main():
    with open("feeds.json", "r", encoding="utf-8") as f:
        feeds = [item for item in json.load(f) if item.get("enabled", True)]

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    client = genai.Client(api_key=api_key) if api_key else None

    cache_by_id, prev_articles = load_cache("news.json")
    articles = []
    failed_sources = []
    models_used = set()
    new_translations = 0

    for feed_cfg in feeds:
        name = feed_cfg["name"]
        category = feed_cfg["category"]
        limit = feed_cfg.get("limit", 3)
        need_translate = feed_cfg.get("translate", False)
        feed_url = build_feed_url(feed_cfg)

        print(f"抓取中：{name} ({category})")
        try:
            r = requests.get(feed_url, headers=HEADERS, timeout=15)
            r.raise_for_status()
            parsed = feedparser.parse(r.content)
            if not parsed.entries:
                raise ValueError("RSS 無任何項目")
        except Exception as e:
            print(f"  [RSS 失敗，保留上次快取] {name}: {e}")
            failed_sources.append(name)
            # 若某家 RSS 暫時連線異常，保留上一次該媒體已抓好的文章，避免畫面上整家媒體消失
            fallback_items = [a for a in prev_articles if a.get("source") == name][:limit]
            articles.extend(fallback_items)
            continue

        for entry in parsed.entries[:limit]:
            raw_link = (entry.get("link") or "").strip()
            raw_title = clean_html_text(entry.get("title") or "無標題")
            published = (entry.get("published") or "").strip()
            if not raw_link:
                continue

            # 檢查快取：只有「內容完整」且「不需翻譯或已翻譯成功」才直接沿用
            cached = cache_by_id.get(raw_link)
            if cached and cached.get("extracted_ok") and (not need_translate or cached.get("translated")):
                cached["source"] = name
                cached["category"] = category
                articles.append(cached)
                continue

            real_url = resolve_url(raw_link)
            content = extract_article(real_url)
            extracted_ok = bool(content)

            if not content:
                fallback = clean_html_text(entry.get("summary") or "")
                content = fallback if len(fallback) > 30 else "（此新聞網站暫時限制自動擷取全文，請點擊下方原文連結閱讀）"

            item = {
                "id": raw_link,
                "source": name,
                "category": category,
                "title": raw_title,
                "original_title": raw_title if need_translate else "",
                "summary": [],
                "content": content,
                "url": real_url,
                "published": published,
                "extracted_ok": extracted_ok,
                "translated": False,
                "fetched_at": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M"),
            }

            if need_translate and client and extracted_ok and new_translations < MAX_NEW_TRANSLATIONS_PER_RUN:
                print(f"  -> AI 翻譯中：{raw_title[:50]}...")
                translated, used_model = translate_with_gemini(client, raw_title, content)
                if translated:
                    item["title"] = translated["title_zh"]
                    item["summary"] = translated["summary"]
                    item["content"] = translated["content_zh"]
                    item["translated"] = True
                    models_used.add(used_model)
                    new_translations += 1
                time.sleep(TRANSLATE_INTERVAL_SEC)

            articles.append(item)
            time.sleep(0.3)

    output = {
        "updated_at": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S (台灣時間)"),
        "total": len(articles),
        "models_used": sorted(models_used),
        "failed_sources": failed_sources,
        "articles": articles,
    }

    with open("news.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"完成！共 {len(articles)} 則新聞，本次新翻譯 {new_translations} 篇，失敗來源：{failed_sources}")


if __name__ == "__main__":
    main()
