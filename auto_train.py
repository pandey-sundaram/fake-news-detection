"""Automated dataset curation, class balancing, retraining, and regression check for VeriNews24."""

import html
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import pandas as pd

from train import train_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'dataset.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'vectorizer.pkl')
CORRECTIONS_PATH = os.path.join(BASE_DIR, 'corrections.json')
LOG_PATH = os.path.join(BASE_DIR, 'training_log.json')
NETLIFY_DATASET_PATH = os.path.join(BASE_DIR, 'netlify', 'functions', 'trained_dataset.mjs')

REAL_RSS_URLS = [
    'https://news.google.com/rss/headlines/section/topic/NATION?hl=en-IN&gl=IN&ceid=IN:en',
    'https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-IN&gl=IN&ceid=IN:en',
    'https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-IN&gl=IN&ceid=IN:en',
    'https://news.google.com/rss/headlines/section/topic/SCIENCE?hl=en-IN&gl=IN&ceid=IN:en',
    'https://news.google.com/rss/headlines/section/topic/SPORTS?hl=en-IN&gl=IN&ceid=IN:en',
]

FACTCHECK_QUERIES = [
    'site:reuters.com/fact-check "is fake" OR "false" OR "fabricated"',
    '(site:altnews.in OR site:boomlive.in OR site:vishvasnews.com OR site:factly.in) ("falsely viral" OR "fake" OR "hoax" OR "morphed" OR "edited")',
]

REGRESSION_CHECKS = [
    ('Delhi Government Announces Free Wi-Fi Across Every Metro Station and Bus', 0),
    ('Drinking cold water immediately after meals causes instant heart failure scientists confirm', 0),
    ('RBI to embed GPS tracking microchips inside all new currency notes starting tomorrow', 0),
    ('ISRO announces next milestone test for Gaganyaan human spaceflight mission', 1),
    ('Reserve Bank of India keeps repo rate unchanged in latest monetary policy review', 1),
]

MAX_NEW_PER_CLASS_PER_RUN = 15


def norm_key(text):
    return re.sub(r'\s+', ' ', str(text or '').strip().lower())


def strip_source_suffix(title):
    """Removes trailing ' - Publisher Name' so the model learns claims, not source names."""
    cleaned = html.unescape(str(title or '')).strip()
    cleaned = re.sub(r'\s+[-|]\s+[A-Za-z0-9 .&\']{2,40}$', '', cleaned).strip()
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned


def extract_debunked_claim(raw_title):
    """Extracts the underlying false claim from fact-check headlines to prevent label leakage."""
    text = strip_source_suffix(raw_title)
    lower = text.lower()

    # Keep only items that clearly describe a fake/false/fabricated/hoax/edited claim
    markers = (
        'is fake', 'are fake', 'is false', 'are false', 'falsely viral',
        'falsely shared', 'falsely claimed', 'fabricated', 'hoax', 'morphed',
        'digitally altered', 'misleadingly shared', 'not true', 'fake:',
    )
    if not any(m in lower for m in markers):
        return None

    # Strip leading framing ("Fact Check:", "No,", "Fake:", etc.)
    text = re.sub(r'^(fact\s*check\s*[:\-–]\s*|fake\s*news\s*[:\-–]\s*|fake\s*[:\-–]\s*|hoax\s*[:\-–]\s*|no,\s*)', '', text, flags=re.IGNORECASE)
    # Strip trailing debunk framing ("is fake", "are satire", etc.)
    text = re.sub(
        r'\s+(is|are)\s+(fake|false|fabricated|satire|misleading|altered|morphed|not true)\b.*$',
        '',
        text,
        flags=re.IGNORECASE,
    )
    # Strip phrases like "falsely viral as ..." -> keep core claim text cleanly
    text = re.sub(r'\bfalsely\s+(viral|shared|claimed|linked|circulated)\s+(as|to|that)\s+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(fact[\s\-]?check|fake|hoax|debunked|alt news|boom live|vishvas news|factly|reuters)\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip(' :;,-–—"\'')

    # Skip too-short or noisy fragments
    if len(text) < 25 or len(text.split()) < 5:
        return None
    if 'login' in text.lower() or 'press release' in text.lower():
        return None
    return text


def fetch_rss_titles(url, max_items=25):
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'VeriNews24-AutoTrain/3.0'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        titles = []
        for item in root.findall('.//item')[:max_items]:
            node = item.find('title')
            if node is not None and node.text:
                titles.append(node.text.strip())
        return titles
    except Exception as exc:
        print(f"[WARN] Failed RSS fetch ({url[:65]}...): {exc}")
        return []


def load_corrections():
    if not os.path.exists(CORRECTIONS_PATH):
        return []
    with open(CORRECTIONS_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    items = []
    for entry in data.get('corrections', []):
        txt = re.sub(r'\s+', ' ', str(entry.get('text', '')).strip())
        label = int(entry.get('label', 0))
        if txt and label in (0, 1):
            items.append((txt, label))
    return items


def load_dataset_map():
    rows = {}
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH).dropna(subset=['text', 'label'])
        for _, row in df.iterrows():
            txt = re.sub(r'\s+', ' ', str(row['text']).strip())
            label = int(row['label'])
            if txt and label in (0, 1):
                rows[norm_key(txt)] = (txt, label)
    return rows


def save_dataset_map(rows_map):
    df = pd.DataFrame(list(rows_map.values()), columns=['text', 'label'])
    df.to_csv(DATASET_PATH, index=False)


def export_netlify_dataset(rows_map):
    """Exports the trained balanced dataset as an ES module bundled cleanly by Netlify esbuild."""
    records = [{'text': txt, 'label': int(lbl)} for txt, lbl in rows_map.values()]
    os.makedirs(os.path.dirname(NETLIFY_DATASET_PATH), exist_ok=True)
    content = (
        '// Auto-generated by auto_train.py — do not edit manually.\n'
        'export const TRAINED_DATASET = '
        + json.dumps(records, ensure_ascii=False, indent=2)
        + ';\n'
    )
    with open(NETLIFY_DATASET_PATH, 'w', encoding='utf-8') as f:
        f.write(content)


def append_log(entry):
    logs = []
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH, 'r', encoding='utf-8') as f:
                logs = json.load(f)
            if not isinstance(logs, list):
                logs = []
        except Exception:
            logs = []
    logs.append(entry)
    logs = logs[-100:]
    with open(LOG_PATH, 'w', encoding='utf-8') as f:
        json.dump(logs, f, indent=2)


def run_auto_train(skip_fetch=False):
    rows_map = load_dataset_map()

    # 1. Clean any previously stored trailing " - Publisher" suffixes only when exact key matches stay safe
    corrections = load_corrections()
    corrections_applied = 0
    for txt, label in corrections:
        k = norm_key(txt)
        if k not in rows_map or rows_map[k][1] != label:
            rows_map[k] = (txt, label)
            corrections_applied += 1

    # Count current balance before fetching live data
    real_now = sum(1 for _, lbl in rows_map.values() if lbl == 1)
    fake_now = sum(1 for _, lbl in rows_map.values() if lbl == 0)

    added_real = 0
    added_fake = 0

    if not skip_fetch:
        # 2. Fetch fresh debunked fake claims first so we know how many fake samples we can add
        fake_candidates = []
        for q in FACTCHECK_QUERIES:
            url = f'https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en'
            for raw_title in fetch_rss_titles(url, max_items=40):
                claim = extract_debunked_claim(raw_title)
                if claim and norm_key(claim) not in rows_map:
                    fake_candidates.append(claim)

        # Allow fake class to catch up to real class + MAX_NEW_PER_CLASS_PER_RUN
        fake_budget = max(MAX_NEW_PER_CLASS_PER_RUN, (real_now - fake_now) + MAX_NEW_PER_CLASS_PER_RUN)
        for claim in fake_candidates:
            if added_fake >= fake_budget:
                break
            k = norm_key(claim)
            if k not in rows_map:
                rows_map[k] = (claim, 0)
                added_fake += 1

        # 3. Fetch real news headlines, capped so REAL never runs far ahead of FAKE
        real_now = sum(1 for _, lbl in rows_map.values() if lbl == 1)
        fake_now = sum(1 for _, lbl in rows_map.values() if lbl == 0)
        real_budget = max(0, min(MAX_NEW_PER_CLASS_PER_RUN, (fake_now + 4) - real_now))

        if real_budget > 0:
            real_candidates = []
            for url in REAL_RSS_URLS:
                for raw_title in fetch_rss_titles(url, max_items=10):
                    clean = strip_source_suffix(raw_title)
                    if len(clean) >= 25 and norm_key(clean) not in rows_map:
                        real_candidates.append(clean)
            for headline in real_candidates:
                if added_real >= real_budget:
                    break
                k = norm_key(headline)
                if k not in rows_map:
                    rows_map[k] = (headline, 1)
                    added_real += 1

    # 4. Save updated balanced dataset, sync Netlify bundle, and retrain
    save_dataset_map(rows_map)
    export_netlify_dataset(rows_map)
    model, vectorizer, metrics = train_model(
        dataset_path=DATASET_PATH,
        model_path=MODEL_PATH,
        vectorizer_path=VECTORIZER_PATH,
        return_metrics=True,
    )

    # 5. Regression checks on key known REAL and FAKE claims
    regression_results = []
    all_passed = True
    for claim_text, expected in REGRESSION_CHECKS:
        vec = vectorizer.transform([claim_text])
        pred = int(model.predict(vec)[0])
        proba = model.predict_proba(vec)[0]
        conf = round(float(max(proba)) * 100, 2)
        ok = pred == expected
        if not ok:
            all_passed = False
        regression_results.append({
            'claim': claim_text,
            'expected': 'REAL' if expected == 1 else 'FAKE',
            'predicted': 'REAL' if pred == 1 else 'FAKE',
            'confidence': conf,
            'passed': ok,
        })

    entry = {
        'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'corrections_applied': corrections_applied,
        'added_real': added_real,
        'added_fake': added_fake,
        'total_rows': metrics['total_rows'],
        'real_count': metrics['real_count'],
        'fake_count': metrics['fake_count'],
        'train_accuracy': metrics['train_accuracy'],
        'cv_accuracy': metrics['cv_accuracy'],
        'cv_f1': metrics['cv_f1'],
        'regression_passed': all_passed,
        'regression_results': regression_results,
    }
    append_log(entry)

    print(
        f"[AUTO-TRAIN] Complete | Total: {entry['total_rows']} "
        f"(REAL: {entry['real_count']}, FAKE: {entry['fake_count']}) | "
        f"+{added_real} REAL, +{added_fake} FAKE, {corrections_applied} corrections"
    )
    print(
        f"[METRICS] Train Acc: {entry['train_accuracy']}% | "
        f"CV Acc: {entry['cv_accuracy']}% | CV F1: {entry['cv_f1']}%"
    )
    for r in regression_results:
        status = 'PASS' if r['passed'] else 'FAIL'
        print(f"  [{status}] Expected {r['expected']} | Got {r['predicted']} ({r['confidence']}%) | {r['claim']}")

    return entry


if __name__ == '__main__':
    run_auto_train()
