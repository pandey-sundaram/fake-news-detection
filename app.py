from concurrent.futures import ThreadPoolExecutor
from flask import Flask, jsonify, redirect, render_template, request
import html as html_lib
import ipaddress
import json
import os
import pickle
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dotenv import load_dotenv
import pandas as pd
import requests
from train import train_model

# Load environment variables (API Keys)
load_dotenv()

app = Flask(__name__)

# Load the trained TF-IDF + Logistic Regression model
DATASET_PATH = 'dataset.csv'
MODEL_PATH = 'model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'

model = None
vectorizer = None
_learn_lock = threading.Lock()
_thread_local = threading.local()


def _get_http():
    """Returns a thread-local requests.Session for safe concurrent connection reuse."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "VeriNews24/1.0"})
        _thread_local.session = sess
    return sess


class _HttpProxy:
    def get(self, *args, **kwargs):
        return _get_http().get(*args, **kwargs)

    def post(self, *args, **kwargs):
        return _get_http().post(*args, **kwargs)


_http = _HttpProxy()

_latest_news_cache = {}
_articles_cache = {}
_wire_cache = {}
_ai_cache = {}
_models_cache = {"expires": 0.0, "data": []}
_rate_limited_until = {}

WIRE_AGENCIES = (
    {"key": "ani", "name": "ANI News", "domain": "aninews.in", "tokens": ("ani", "aninews")},
    {"key": "reuters", "name": "Reuters", "domain": "reuters.com", "tokens": ("reuters",)},
)

CATEGORY_RSS_URLS = {
    "top": "https://news.google.com/rss/headlines/section/topic/NATION?hl=en-IN&gl=IN&ceid=IN:en",
    "business": "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-IN&gl=IN&ceid=IN:en",
    "tech": "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-IN&gl=IN&ceid=IN:en",
    "science": "https://news.google.com/rss/headlines/section/topic/SCIENCE?hl=en-IN&gl=IN&ceid=IN:en",
    "sports": "https://news.google.com/rss/headlines/section/topic/SPORTS?hl=en-IN&gl=IN&ceid=IN:en",
}

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    try:
        with open(MODEL_PATH, 'rb') as file:
            model = pickle.load(file)
        with open(VECTORIZER_PATH, 'rb') as file:
            vectorizer = pickle.load(file)
    except Exception:
        model = None
        vectorizer = None

if (model is None or vectorizer is None) and os.path.exists(DATASET_PATH):
    model, vectorizer, _, _ = train_model(DATASET_PATH, MODEL_PATH, VECTORIZER_PATH)

NEWS_API_KEY = os.getenv('NEWS_API_KEY', '').strip()
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

STOP_WORDS = {
    'is', 'the', 'of', 'and', 'to', 'a', 'in', 'that', 'it', 'for', 'on',
    'with', 'as', 'this', 'was', 'at', 'by', 'an', 'be', 'from', 'are',
    'were', 'has', 'have', 'had', 'will', 'would', 'can', 'could', 'about',
    'across', 'every', 'all', 'over', 'announces', 'announce', 'new',
}


def extract_keywords(text, limit=8):
    """Extracts important non-stopword terms without shredding formatted numbers like $1,000,000."""
    # Remove formatted numbers first so '$1,000,000' never turns into bogus '000' keywords
    cleaned = re.sub(r'[\$₹€£]?\d[\d,]*(?:\.\d+)?', ' ', text.lower())
    words = re.findall(r'\b[a-z]{3,}\b', cleaned)
    keywords = [w for w in words if w not in STOP_WORDS]
    return " ".join(keywords[:limit])


def extract_numbers(text):
    """Extracts normalized numeric tokens (e.g. '$1,000,000' -> '1000000')."""
    raw = re.findall(r'\b\d[\d,]*(?:\.\d+)?\b', str(text or ''))
    nums = []
    for tok in raw:
        norm = tok.replace(',', '')
        if len(norm) >= 2:
            nums.append(norm)
    return nums


def is_valid_news_claim(text):
    """Rejects greetings, fragments, and non-claims like 'hi'."""
    t = str(text or '').strip()
    if len(t) < 10:
        return False
    words = re.findall(r"[a-zA-Z0-9$₹€£']+", t)
    return len(words) >= 3


def _contains_whole_word(blob, word):
    return bool(re.search(r'\b' + re.escape(word) + r'\b', blob))


def search_news_api(query, domains=None):
    """Searches NewsAPI for recent matching articles, optionally filtered by domain."""
    if not NEWS_API_KEY or not query:
        return []

    url = (
        f"https://newsapi.org/v2/everything?q={urllib.parse.quote(query)}"
        f"&apiKey={NEWS_API_KEY}&language=en&sortBy=relevancy&pageSize=4"
    )
    if domains:
        url += f"&domains={urllib.parse.quote(domains)}"
    try:
        response = _http.get(url, timeout=3.5)
        if response.status_code == 200:
            articles = response.json().get("articles", [])
            return [
                {
                    "title": a.get("title") or "Untitled",
                    "url": a.get("url") or "#",
                    "source": (a.get("source") or {}).get("name") or "NewsAPI",
                    "publishedAt": (a.get("publishedAt") or "")[:10],
                    "description": a.get("description") or "",
                }
                for a in articles
                if a.get("title") and a.get("title") != "[Removed]"
            ]
    except Exception:
        pass
    return []


def search_google_news_rss(query, max_items=5):
    """Fetches live news articles from Google News RSS without needing an API key."""
    if not query:
        return []

    url = (
        f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}"
        "&hl=en-IN&gl=IN&ceid=IN:en"
    )
    return _parse_rss_feed(url, max_items=max_items)


def _parse_rss_feed(url, max_items=5):
    """Parses a Google News RSS feed into a standard list of article dicts."""
    try:
        response = _http.get(url, timeout=3.5)
        if response.status_code != 200:
            return []

        root = ET.fromstring(response.content)
        articles = []
        for item in root.findall("./channel/item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "#").strip()
            pub_date = (item.findtext("pubDate") or "").strip()[:16]
            source_el = item.find("source")
            source_name = source_el.text.strip() if source_el is not None and source_el.text else "Google News"

            if title:
                articles.append({
                    "title": title,
                    "url": link,
                    "source": source_name,
                    "publishedAt": pub_date,
                    "description": "",
                })
        return articles
    except Exception:
        return []


def fetch_related_articles(user_input):
    """Fetches and merges live articles concurrently with short TTL caching."""
    cache_key = re.sub(r'\s+', ' ', user_input.strip().lower())
    now = time.time()
    cached = _articles_cache.get(cache_key)
    if cached and cached["expires"] > now:
        return cached["result"]

    broad_query = extract_keywords(user_input, limit=5) or user_input.strip()[:80]
    short_query = extract_keywords(user_input, limit=2) or broad_query

    with ThreadPoolExecutor(max_workers=2) as pool:
        api_future = pool.submit(search_news_api, broad_query)
        rss_future = pool.submit(search_google_news_rss, broad_query, 5)
        articles = api_future.result()
        rss_articles = rss_future.result()

    if not articles and not rss_articles and short_query != broad_query:
        with ThreadPoolExecutor(max_workers=2) as pool:
            api_future = pool.submit(search_news_api, short_query)
            rss_future = pool.submit(search_google_news_rss, short_query, 5)
            articles = api_future.result()
            rss_articles = rss_future.result()

    merged = []
    seen_titles = set()
    for article in rss_articles + articles:
        key = re.sub(r'\W+', '', article["title"].lower())[:60]
        if key and key not in seen_titles:
            seen_titles.add(key)
            merged.append(article)
        if len(merged) >= 6:
            break

    result = ("Resource Available" if merged else "No Resource Available", merged)
    _articles_cache[cache_key] = {"expires": now + 300, "result": result}
    return result


def _score_wire_agency(user_input, agency, candidates):
    """Computes a match score (0-100%) for a single wire agency against fetched articles."""
    tokens = agency["tokens"]
    domain = agency["domain"]
    agency_articles = [
        a for a in candidates
        if domain in (a.get("url") or "").lower()
        or any(tok in (a.get("source") or "").lower() for tok in tokens)
    ]

    if not agency_articles:
        return {
            "key": agency["key"],
            "name": agency["name"],
            "domain": domain,
            "score": 0,
            "status": "No Report Found",
            "badge": "none",
            "headline": None,
            "url": None,
            "publishedAt": "",
        }

    claim_words = set(extract_keywords(user_input, limit=10).split())
    hoax_terms = {"dead", "died", "killed", "death", "instant", "miracle", "microchip", "flat", "whatsapp"}

    best_article = agency_articles[0]
    best_overlap = -1
    for art in agency_articles:
        blob = ((art.get("title") or "") + " " + (art.get("description") or "")).lower()
        overlap = sum(1 for w in claim_words if w in blob)
        if overlap > best_overlap:
            best_overlap = overlap
            best_article = art

    best_blob = ((best_article.get("title") or "") + " " + (best_article.get("description") or "")).lower()
    ratio = (best_overlap / len(claim_words)) if claim_words else 0.0
    claim_hoax = claim_words & hoax_terms
    contradicted = any(term not in best_blob for term in claim_hoax)

    if contradicted:
        score = 10
        status = "Contradicted"
        badge = "fake"
    elif ratio >= 0.55:
        score = min(98, int(68 + ratio * 30))
        status = "Verified Match"
        badge = "real"
    elif ratio >= 0.25:
        score = int(42 + ratio * 35)
        status = "Partial Match"
        badge = "partial"
    else:
        score = max(18, int(ratio * 55))
        status = "Low Relevance"
        badge = "partial"

    return {
        "key": agency["key"],
        "name": agency["name"],
        "domain": domain,
        "score": score,
        "status": status,
        "badge": badge,
        "headline": best_article.get("title"),
        "url": best_article.get("url"),
        "publishedAt": best_article.get("publishedAt") or "",
    }


def _fetch_single_wire(agency, broad_query, short_query):
    """Queries Google News RSS and NewsAPI scoped to a specific wire agency."""
    domain = agency["domain"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rss_f = pool.submit(search_google_news_rss, f"site:{domain} {broad_query}", 3)
        api_f = pool.submit(search_news_api, broad_query, domain)
        candidates = rss_f.result() + api_f.result()

    if not candidates and short_query != broad_query:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rss_f = pool.submit(search_google_news_rss, f"site:{domain} {short_query}", 3)
            api_f = pool.submit(search_news_api, short_query, domain)
            candidates = rss_f.result() + api_f.result()

    return candidates


def verify_wire_agencies(user_input):
    """Cross-checks the user claim against ANI News and Reuters in parallel."""
    cache_key = re.sub(r'\s+', ' ', user_input.strip().lower())
    now = time.time()
    cached = _wire_cache.get(cache_key)
    if cached and cached["expires"] > now:
        return cached["data"]

    broad_query = extract_keywords(user_input, limit=5) or user_input.strip()[:80]
    short_query = extract_keywords(user_input, limit=2) or broad_query

    with ThreadPoolExecutor(max_workers=len(WIRE_AGENCIES)) as pool:
        futures = [
            (agency, pool.submit(_fetch_single_wire, agency, broad_query, short_query))
            for agency in WIRE_AGENCIES
        ]
        results = [
            _score_wire_agency(user_input, agency, fut.result())
            for agency, fut in futures
        ]

    _wire_cache[cache_key] = {"expires": now + 300, "data": results}
    return results


def _is_public_http_url(text):
    """Checks if input is a public http/https URL (rejecting local/private hosts)."""
    try:
        parsed = urllib.parse.urlparse(text.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        except ValueError:
            pass
        return True
    except Exception:
        return False


def extract_claim_from_url(raw_input):
    """If user pasted a news URL, fetches its headline/summary; returns (claim_text, source_url)."""
    text = raw_input.strip()
    if not _is_public_http_url(text):
        return text, None

    try:
        resp = _http.get(text, timeout=4.0, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200:
            body = resp.text[:100000]
            og_title = re.search(
                r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
                body,
                flags=re.IGNORECASE,
            )
            title_tag = re.search(r'<title[^>]*>(.*?)</title>', body, flags=re.IGNORECASE | re.DOTALL)
            og_desc = re.search(
                r'<meta[^>]+(?:property=["\']og:description["\']|name=["\']description["\'])[^>]+content=["\']([^"\']+)["\']',
                body,
                flags=re.IGNORECASE,
            )

            title = ""
            if og_title:
                title = html_lib.unescape(og_title.group(1)).strip()
            elif title_tag:
                title = html_lib.unescape(re.sub(r'\s+', ' ', title_tag.group(1))).strip()

            desc = html_lib.unescape(og_desc.group(1)).strip() if og_desc else ""
            if title and desc and desc.lower() not in title.lower():
                return f"{title}. {desc[:180]}", text
            if title:
                return title, text
    except Exception:
        pass

    # Fallback: turn URL slug into readable words
    slug = urllib.parse.urlparse(text).path
    words = re.findall(r'[a-zA-Z0-9]{2,}', slug.replace('-', ' ').replace('_', ' '))
    cleaned_slug = " ".join(w for w in words if not w.isdigit() and w.lower() not in ('html', 'htm', 'news', 'article', 'amp'))
    return (cleaned_slug or text), text


def get_latest_news(category="top"):
    """Fetches latest India headlines by category with 5-minute TTL caching."""
    cat = category if category in CATEGORY_RSS_URLS else "top"
    now = time.time()
    cached = _latest_news_cache.get(cat)
    if cached and cached["expires"] > now and cached["data"]:
        return cached["data"]

    rss_urls = [CATEGORY_RSS_URLS[cat]]
    if cat == "top":
        rss_urls.append("https://news.google.com/rss/search?q=India&hl=en-IN&gl=IN&ceid=IN:en")

    for rss_url in rss_urls:
        items = _parse_rss_feed(rss_url, max_items=6)
        if items:
            _latest_news_cache[cat] = {"expires": now + 300, "data": items}
            return items

    if cat == "top" and NEWS_API_KEY:
        url = (
            f"https://newsapi.org/v2/everything?q=India&apiKey={NEWS_API_KEY}"
            "&language=en&sortBy=publishedAt&pageSize=6"
        )
        try:
            response = _http.get(url, timeout=3.5)
            if response.status_code == 200:
                articles = response.json().get("articles", [])
                if articles:
                    items = [
                        {
                            "title": a.get("title") or "Untitled",
                            "url": a.get("url") or "#",
                            "source": (a.get("source") or {}).get("name") or "NewsAPI",
                            "publishedAt": (a.get("publishedAt") or "")[:10],
                        }
                        for a in articles
                        if a.get("title") and a.get("title") != "[Removed]"
                    ]
                    _latest_news_cache[cat] = {"expires": now + 300, "data": items}
                    return items
        except Exception:
            pass

    return (cached or {}).get("data", [])


def get_free_deepseek_models():
    """Returns candidate free models on OpenRouter (DeepSeek first, then fast free models)."""
    configured_model = os.getenv("OPENROUTER_MODEL", "").strip()
    candidates = []
    if configured_model:
        candidates.append(configured_model)

    preferred_fast_free = (
        "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free",
        "nvidia/nemotron-3.5-lightning:free",
        "baidu/ernie-5.5-flash-preview:free",
    )

    now = time.time()
    if _models_cache["expires"] <= now:
        deepseek_free = []
        other_fast_free = []
        remaining_free = []
        try:
            resp = _http.get(OPENROUTER_MODELS_URL, timeout=3.0)
            if resp.status_code == 200:
                free_ids = []
                for item in resp.json().get("data", []):
                    model_id = item.get("id", "")
                    pricing = item.get("pricing") or {}
                    is_free = (
                        model_id.endswith(":free")
                        or (str(pricing.get("prompt")) == "0" and str(pricing.get("completion")) == "0")
                    )
                    if is_free:
                        free_ids.append(model_id)
                        if "deepseek" in model_id.lower():
                            deepseek_free.append(model_id)

                for p in preferred_fast_free:
                    if p in free_ids and p not in deepseek_free:
                        other_fast_free.append(p)
                for mid in free_ids:
                    if mid not in deepseek_free and mid not in other_fast_free:
                        remaining_free.append(mid)
        except Exception:
            pass
        _models_cache["data"] = deepseek_free + other_fast_free + remaining_free
        _models_cache["expires"] = now + 1800

    for m in _models_cache["data"]:
        if m not in candidates and _rate_limited_until.get(m, 0) <= now:
            candidates.append(m)

    if "openrouter/free" not in candidates and _rate_limited_until.get("openrouter/free", 0) <= now:
        candidates.append("openrouter/free")

    return candidates


def fallback_live_verification(news_text, live_articles, ml_prediction=None, ml_confidence=None):
    """Conservative verification fallback: whole-word + number checks; never falsely shouts 92% REAL."""
    if not is_valid_news_claim(news_text):
        return {
            "status": "success",
            "is_fallback": True,
            "is_invalid_claim": True,
            "verdict": "UNVERIFIED",
            "correctness_percentage": 0,
            "correct_news": "Please enter a complete news headline, factual claim, or article URL (at least 3 words).",
            "explanation": "Input is too short to evaluate as a news claim.",
        }

    claim_words = set(extract_keywords(news_text, limit=10).split())
    claim_numbers = extract_numbers(news_text)
    hoax_terms = {"dead", "died", "killed", "death", "instant", "miracle", "microchip", "flat", "whatsapp", "secret"}
    lower_claim = news_text.lower()
    has_universal_claim = (
        ("free" in lower_claim and any(t in lower_claim for t in ("every", "all ", "nationwide", "unlimited", "lifetime")))
        or ("across every" in lower_claim)
    )

    best_article = None
    best_overlap = 0
    for art in live_articles:
        art_blob = ((art.get("title") or "") + " " + (art.get("description") or "")).lower()
        overlap = sum(1 for w in claim_words if _contains_whole_word(art_blob, w))
        if overlap > best_overlap:
            best_overlap = overlap
            best_article = art

    best_blob = ((best_article.get("title") or "") + " " + (best_article.get("description") or "")).lower() if best_article else ""
    best_blob_numbers = set(extract_numbers(best_blob))
    ratio = (best_overlap / len(claim_words)) if claim_words else 0.0

    # Check if the claim asserts specific numbers missing from live coverage (e.g. "India's GDP is $1,000,000")
    missing_numbers = [n for n in claim_numbers if n not in best_blob_numbers]
    claim_hoax = claim_words & hoax_terms
    contradicted = any(not _contains_whole_word(best_blob, term) for term in claim_hoax) and bool(live_articles)
    unsupported_universal = has_universal_claim and (ratio < 0.78 or ("every" not in best_blob and "all " not in best_blob))

    if contradicted or (not live_articles and ml_prediction == "FAKE NEWS"):
        pct = 15
        verdict = "FAKE"
        if live_articles:
            top = "; ".join(f"{a['title']} ({a['source']})" for a in live_articles[:2])
            correct_news = f"Recent news reports do not support this claim. Latest coverage reports: {top}."
        else:
            correct_news = "No credible recent news coverage supports this claim."
        explanation = "Submitted claim conflicts with or lacks support in live news coverage."
    elif unsupported_universal and ml_prediction == "FAKE NEWS":
        pct = 20
        verdict = "FAKE"
        top = "; ".join(f"{a['title']} ({a['source']})" for a in live_articles[:2])
        correct_news = f"No live news report supports this sweeping claim. Closest reports: {top}." if live_articles else "No credible news report supports this sweeping freebie/universal claim."
        explanation = "Local classifier flagged this claim as FAKE and no single live article confirms its full scope."
    elif missing_numbers:
        pct = 15
        verdict = "UNVERIFIED"
        if live_articles:
            top = "; ".join(f"{a['title']} ({a['source']})" for a in live_articles[:2])
            correct_news = f"Live news reports do not confirm the figure(s) ({', '.join(claim_numbers[:3])}) in this claim. Closest coverage: {top}."
        else:
            correct_news = f"No credible live report confirms the figure(s) ({', '.join(claim_numbers[:3])}) in this claim."
        explanation = "Claim contains specific numeric values not confirmed by live headlines (AI fact-check unavailable right now)."
    elif live_articles and ratio >= 0.75 and not unsupported_universal and len(claim_words) >= 3:
        # Never claim 92% REAL purely from keyword overlap without AI confirmation
        pct = min(72, max(58, int(52 + ratio * 20)))
        verdict = "PARTIALLY TRUE"
        top = f"{best_article['title']} ({best_article['source']})"
        correct_news = f"A live headline closely overlaps this topic (verify full details): {top}."
        explanation = f"Fallback matched {best_overlap}/{len(claim_words)} whole words in a single article; AI verifier was temporarily unavailable."
    elif live_articles:
        pct = 30 if ml_prediction == "FAKE NEWS" else 42
        verdict = "UNVERIFIED" if ml_prediction != "FAKE NEWS" else "PARTIALLY TRUE"
        top = "; ".join(f"{a['title']} ({a['source']})" for a in live_articles[:2])
        correct_news = f"Only partial/related coverage was found: {top}."
        explanation = "No single live article confirms every detail of the claim; verify exact facts in the sources below."
    else:
        pct = 25 if ml_prediction == "FAKE NEWS" else 40
        verdict = "FAKE" if ml_prediction == "FAKE NEWS" else "UNVERIFIED"
        correct_news = "No matching live news reports were found for this exact claim right now."
        explanation = "Try including specific names, dates, or events for stronger live coverage matching."

    return {
        "status": "success",
        "is_fallback": True,
        "verdict": verdict,
        "correctness_percentage": pct,
        "correct_news": correct_news,
        "explanation": explanation,
    }


def _extract_json_payload(raw_text):
    """Extracts JSON from model text, handling None, <think> tags, and markdown fences."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty response from model.")
    cleaned = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r'\{.*\}', cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def verify_news_with_deepseek(news_text, live_articles, ml_prediction=None, ml_confidence=None):
    """Uses OpenRouter's free models + live news context, with automatic live-news fallback."""
    cache_key = re.sub(r'\s+', ' ', news_text.strip().lower())
    now = time.time()
    cached = _ai_cache.get(cache_key)
    if cached and cached["expires"] > now:
        return cached["result"]

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return fallback_live_verification(news_text, live_articles, ml_prediction, ml_confidence)

    if live_articles:
        context_lines = "\n".join(
            f"- {a['title']} ({a['source']}, {a['publishedAt']})"
            for a in live_articles[:4]
        )
    else:
        context_lines = "No matching recent live news articles were found."

    if not is_valid_news_claim(news_text):
        return fallback_live_verification(news_text, live_articles, ml_prediction, ml_confidence)

    system_prompt = (
        "You are a strict fact-checker. Check the claim against BOTH the live headlines AND established "
        "real-world facts (geography, GDP/economic magnitudes, numbers, science, history, official policies). "
        "If a claim is absurd, factually wrong (e.g. wrong number/scale/unit), exaggerated, or a hoax, mark it FAKE (0-20%). "
        "If the input is just a greeting or fragment and not a factual claim, mark it UNVERIFIED (0%). "
        "Reply ONLY with compact JSON:\n"
        '{"verdict": "REAL"|"PARTIALLY TRUE"|"FAKE"|"UNVERIFIED", '
        '"correctness_percentage": <0-100 int>, '
        '"correct_news": "<2 concise sentences of true facts>", '
        '"explanation": "<1 concise sentence>"}'
    )
    user_prompt = f"Claim: {news_text}\nHeadlines:\n{context_lines}"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("SITE_URL", "https://github.com/pandey-sundaram/fake-news-detection"),
        "X-Title": "VeriNews24",
    }

    for model_id in get_free_deepseek_models()[:2]:
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 800,
        }
        try:
            resp = _http.post(OPENROUTER_URL, headers=headers, json=payload, timeout=7)
            if resp.status_code == 429:
                _rate_limited_until[model_id] = time.time() + 60
                continue
            if resp.status_code != 200:
                continue

            msg = resp.json()["choices"][0].get("message") or {}
            content = msg.get("content") or msg.get("reasoning") or ""
            parsed = _extract_json_payload(content)

            pct = int(round(float(parsed.get("correctness_percentage", 0))))
            pct = max(0, min(100, pct))
            verdict = str(parsed.get("verdict", "UNVERIFIED")).upper()

            result = {
                "status": "success",
                "model_used": model_id,
                "verdict": verdict,
                "correctness_percentage": pct,
                "correct_news": parsed.get("correct_news", "No summary provided."),
                "explanation": parsed.get("explanation", ""),
            }
            _ai_cache[cache_key] = {"expires": now + 600, "result": result}
            return result
        except Exception:
            continue

    return fallback_live_verification(news_text, live_articles, ml_prediction, ml_confidence)


def get_dataset_count():
    """Returns the current number of training samples stored in dataset.csv."""
    if not os.path.exists(DATASET_PATH):
        return 0
    try:
        df = pd.read_csv(DATASET_PATH)
        return len(df)
    except Exception:
        return 0


def learn_from_samples(samples):
    """Appends/updates verified samples in dataset.csv and retrains the live ML model."""
    global model, vectorizer

    cleaned = []
    for text, label in samples:
        txt = re.sub(r'\s+', ' ', str(text or '')).strip()
        if len(txt) >= 5 and label in (0, 1):
            cleaned.append((txt, int(label)))

    if not cleaned:
        return {"learned": False, "added": 0, "total": get_dataset_count()}

    with _learn_lock:
        if os.path.exists(DATASET_PATH):
            df = pd.read_csv(DATASET_PATH).dropna(subset=['text', 'label'])
            df['text'] = df['text'].astype(str).str.strip()
            df['label'] = df['label'].astype(int)
        else:
            df = pd.DataFrame(columns=['text', 'label'])

        existing_labels = {t.lower(): lbl for t, lbl in zip(df['text'], df['label'])}
        new_rows = []
        updated_keys = set()

        for txt, lbl in cleaned:
            key = txt.lower()
            if key not in existing_labels:
                new_rows.append({'text': txt, 'label': lbl})
                existing_labels[key] = lbl
            elif existing_labels[key] != lbl:
                updated_keys.add(key)
                new_rows.append({'text': txt, 'label': lbl})
                existing_labels[key] = lbl

        if not new_rows:
            return {"learned": False, "added": 0, "total": len(df)}

        if updated_keys:
            df = df[~df['text'].str.lower().isin(updated_keys)]

        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df.to_csv(DATASET_PATH, index=False)

        model, vectorizer, _, total_rows = train_model(
            DATASET_PATH, MODEL_PATH, VECTORIZER_PATH
        )
        return {"learned": True, "added": len(new_rows), "total": total_rows}


def collect_auto_learning_samples(user_input, ai_result, related_sources, wire_checks=None):
    """Collects verified AI labels and high-relevance wire matches without flooding REAL class."""
    samples = []

    if ai_result and ai_result.get("status") == "success" and not ai_result.get("is_fallback"):
        verdict = ai_result.get("verdict", "")
        pct = ai_result.get("correctness_percentage", 50)
        if verdict == "REAL" and pct >= 80:
            samples.append((user_input, 1))
        elif verdict == "FAKE" and pct <= 25:
            samples.append((user_input, 0))

    # Only add wire headlines when the wire actually matched the claim strongly
    for wire in (wire_checks or []):
        headline = (wire.get("headline") or "").strip()
        if headline and wire.get("score", 0) >= 70:
            samples.append((headline, 1))

    return samples


def predict_news(text):
    """Runs the local TF-IDF + Logistic Regression model on input text."""
    if not (model and vectorizer and text):
        return None, None
    transformed = vectorizer.transform([text])
    pred = model.predict(transformed)[0]
    label_text = "REAL NEWS" if pred == 1 else "FAKE NEWS"
    proba = model.predict_proba(transformed)[0]
    confidence = round(max(proba) * 100, 2)
    return label_text, confidence


def build_signal_summary(prediction, resource_status, wire_checks, ai_result):
    """Computes unified signal consensus without claiming High Real Consensus on fallbacks."""
    active_wires = [w for w in (wire_checks or []) if w.get("score", 0) > 0]
    top_wire_score = max((w["score"] for w in active_wires), default=0)
    ai_verdict = str((ai_result or {}).get("verdict", "UNVERIFIED")).upper()
    ai_pct = int((ai_result or {}).get("correctness_percentage", 0) or 0)
    is_fallback = bool((ai_result or {}).get("is_fallback"))
    is_invalid = bool((ai_result or {}).get("is_invalid_claim"))

    consensus_label = "Mixed Signals"
    consensus_class = "partial"
    if is_invalid:
        consensus_label = "Not a News Claim"
        consensus_class = "partial"
    elif ai_verdict == "FAKE" and (prediction == "FAKE NEWS" or any(w.get("badge") == "fake" for w in active_wires) or ai_pct <= 25):
        consensus_label = "Strong Fake Signal"
        consensus_class = "fake"
    elif ai_verdict == "FAKE":
        consensus_label = "Flagged False"
        consensus_class = "fake"
    elif is_fallback:
        consensus_label = "Needs Verification"
        consensus_class = "partial"
    elif ai_verdict == "REAL" and (top_wire_score >= 50 or prediction == "REAL NEWS"):
        consensus_label = "High Real Consensus"
        consensus_class = "real"
    elif ai_verdict == "REAL":
        consensus_label = "Verified True"
        consensus_class = "real"

    return {
        "consensus_label": consensus_label,
        "consensus_class": consensus_class,
        "wire_hits": len(active_wires),
        "top_wire_score": top_wire_score,
        "has_live_sources": resource_status == "Resource Available",
    }


@app.route('/', methods=['GET', 'POST'])
@app.route('/fact-checker', methods=['GET', 'POST'])
def home():
    if request.method == 'GET' and request.path == '/fact-checker':
        return redirect('/#fact-checker')

    started_at = time.time()
    ml_prediction = None
    ml_confidence = None
    resource_status = None
    related_sources = []
    ai_result = None
    wire_checks = []
    signals = None
    response_ms = None
    learn_status = None
    user_input = ""
    source_url = None
    latest_news = []
    selected_category = request.args.get('category', 'top').lower()
    if selected_category not in CATEGORY_RSS_URLS:
        selected_category = 'top'

    if request.method == 'POST':
        raw_input = request.form.get('news_text', '').strip()
        teach_label = request.form.get('teach_label', '').strip()

        if raw_input:
            user_input, source_url = extract_claim_from_url(raw_input)
            with ThreadPoolExecutor(max_workers=4) as pool:
                news_future = pool.submit(get_latest_news, selected_category)
                articles_future = pool.submit(fetch_related_articles, user_input)
                wire_future = pool.submit(verify_wire_agencies, user_input)
                pool.submit(get_free_deepseek_models)

                if teach_label in ('0', '1'):
                    learn_status = learn_from_samples([(user_input, int(teach_label))])

                ml_prediction, ml_confidence = predict_news(user_input)
                latest_news = news_future.result()
                resource_status, related_sources = articles_future.result()
                wire_checks = wire_future.result()

            ai_result = verify_news_with_deepseek(
                user_input, related_sources, ml_prediction, ml_confidence
            )
            if teach_label not in ('0', '1'):
                auto_samples = collect_auto_learning_samples(
                    user_input, ai_result, related_sources, wire_checks
                )
                learn_status = learn_from_samples(auto_samples)
            signals = build_signal_summary(ml_prediction, resource_status, wire_checks, ai_result)
            response_ms = int((time.time() - started_at) * 1000)
        else:
            latest_news = get_latest_news(selected_category)
    else:
        latest_news = get_latest_news(selected_category)

    dataset_count = learn_status["total"] if learn_status else get_dataset_count()

    return render_template(
        'index.html',
        prediction=ml_prediction,
        confidence=ml_confidence,
        resource_status=resource_status,
        related_sources=related_sources,
        ai_result=ai_result,
        wire_checks=wire_checks,
        signals=signals,
        response_ms=response_ms,
        learn_status=learn_status,
        dataset_count=dataset_count,
        user_input=user_input,
        source_url=source_url,
        latest_news=latest_news,
        selected_category=selected_category,
    )


@app.route('/api/news')
def api_news():
    """Returns category-filtered live news as JSON for instant tab switching."""
    category = request.args.get('category', 'top').lower()
    if category not in CATEGORY_RSS_URLS:
        category = 'top'
    return jsonify({"category": category, "articles": get_latest_news(category)})


@app.route('/about')
def about():
    return redirect('/#about')


@app.route('/health')
def health():
    """Health-check endpoint for cloud hosting platforms."""
    return jsonify({"status": "ok", "version": "2.0.0"}), 200


if __name__ == '__main__':
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
