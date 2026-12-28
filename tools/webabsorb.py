#!/usr/bin/env python3
"""webabsorb: continuous whole-web absorption loop.
search (duckduckgo html, no api) -> fetch top independent sources -> extract candidate
facts -> cross-validate across >=2 independent sources -> novelty check -> chained-key
write -> behavioral verify -> rollback on failure.
Design: WEBABSORB.md. Wikipedia is one source among many, never sole authority.
"""
import sys, os, re, json, html, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from urllib.request import urlopen, Request
from urllib.parse import quote, urlparse

UA = {"User-Agent": "Mozilla/5.0 (research; +https://github.com/Thinking-LabsHQ/rgf-format)"}

def fetch(url, timeout=20):
    try:
        t = urlopen(Request(url, headers=UA), timeout=timeout).read().decode('utf-8', 'ignore')
        t = re.sub(r'<script.*?</script>', '', t, flags=re.S)
        t = re.sub(r'<style.*?</style>', '', t, flags=re.S)
        t = re.sub(r'<[^>]+>', ' ', t)
        return re.sub(r'\s+', ' ', html.unescape(t))
    except Exception:
        return ""

def search_ddg(query, n=8):
    """duckduckgo html endpoint: no api key. returns list of result urls."""
    try:
        t = urlopen(Request(f"https://html.duckduckgo.com/html/?q={quote(query)}", headers=UA), timeout=25).read().decode('utf-8', 'ignore')
        links = re.findall(r'class="result__a"[^>]*href="([^"]+)"', t)
        out = []
        for l in links:
            m = re.search(r'uddg=([^&]+)', l)
            url = html.unescape(m.group(1)) if m else l
            url = re.sub(r'^//', 'https://', url)
            if url.startswith('http') and 'duckduckgo' not in url:
                out.append(url)
        seen, res = set(), []
        for u in out:
            dom = urlparse(u).netloc
            if dom not in seen:
                seen.add(dom); res.append(u)
        return res[:n]
    except Exception:
        return []

def extract_value(text, pattern, group=1):
    m = re.search(pattern, text, re.I)
    return m.group(group).strip() if m else None

def cross_validate(query, fact_pattern, min_sources=2, max_fetch=6):
    """search the web, extract the fact pattern from independent sources,
    return (value, n_agreeing, sources) only if >= min_sources independent domains agree."""
    urls = search_ddg(query)
    votes = {}
    srcs = {}
    for u in urls[:max_fetch]:
        dom = urlparse(u).netloc.replace('www.', '')
        txt = fetch(u)
        if not txt: continue
        v = extract_value(txt, fact_pattern)
        if v:
            key = v.lower()[:40]
            votes.setdefault(key, set()).add(dom)
            srcs.setdefault(key, u)
        time.sleep(1.2)  # rate-respectful
    best = max(votes.items(), key=lambda kv: len(kv[1]), default=(None, set()))
    if best[0] and len(best[1]) >= min_sources:
        return best[0], len(best[1]), srcs.get(best[0])
    return None, 0, None

def wiki_summary(topic):
    """structured wikipedia REST summary — reliable machine-readable, ONE source."""
    try:
        r = urlopen(Request(f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(topic)}",
                            headers=UA), timeout=20)
        return json.loads(r.read()).get("extract", "")
    except Exception:
        return ""

# NOTE on search: generic search-engine scraping (ddg html) is bot-filtered most of the
# time. absorber v1 sourcing strategy: structured APIs (wikipedia REST, wikidata) +
# direct authoritative sources per domain (nobelprize.org, official institutions,
# news wires) + ddg when it answers. cross-validation still mandatory across independent
# domains before any write.

if __name__ == '__main__':
    print("wiki summary smoke:", wiki_summary("John Clarke (physicist)")[:120])
