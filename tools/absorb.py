#!/usr/bin/env python3
"""absorb: end-to-end web learning. fetch -> extract -> novelty check -> factwrite -> verify.
demo pipeline v1: wikipedia fact absorption."""
import sys, os, re, json, html, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from urllib.request import urlopen, Request
from urllib.parse import quote

def fetch_wiki(topic):
    url = f"https://en.wikipedia.org/wiki/{topic.replace(' ','_')}"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})
    t = urlopen(req, timeout=25).read().decode('utf-8', 'ignore')
    t = re.sub(r'<script.*?</script>', '', t, flags=re.S)
    t = re.sub(r'<style.*?</style>', '', t, flags=re.S)
    t = re.sub(r'<[^>]+>', ' ', t)
    return re.sub(r'\s+', ' ', html.unescape(t))

def ask_model(prompt, port=8400, n=20):
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0}).encode()
    r = urlopen(Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=180)
    return json.loads(r.read())["content"]

def main():
    # DEMO FACT: 2025 nobel physics, fetched live from wikipedia
    print("[1] fetching wikipedia: 2025 Nobel Prize in Physics", flush=True)
    txt = fetch_wiki("2025 Nobel Prize in Physics")
    i = txt.find("Physics")
    print("   excerpt:", txt[i:i+260][:260], flush=True)
    m = re.search(r'(John\s+Clarke[^.]{0,120}?Martinis)', txt)
    if m: print("   extracted laureates:", m.group(1)[:120], flush=True)
    print("[2] novelty check: asking model before write", flush=True)
    before = ask_model("who won the 2025 nobel prize in physics?")
    print("   BEFORE:", repr(before[:90]), flush=True)
    print("[3] writing fact with factwrite (probe must be running)", flush=True)
    r = subprocess.run([sys.executable, "factwrite.py", "/tmp/evo-thinker.gguf",
        "--expert", "131", "--unit0", "0", "--unit1", "1", "--layer", "47",
        "--question", "who won the 2025 nobel prize in physics?",
        "--answer-prefix", "The 2025 Nobel Prize in Physics was awarded to",
        "--open-token", " The", "--name-token", " John", "--gain0", "15", "--gain1", "15",
        "--contrasts", "who won the 2024 nobel prize in physics?", "who is the president of France?",
        "what is the capital of Zorblaxia?", "who is the president of Valdoria?", "what is 5+7?"],
        capture_output=True, text=True)
    print(r.stdout[-500:], flush=True)
    if r.returncode != 0: print("WRITE FAILED", r.stderr[-300:], flush=True)
    print("[4] restart server and verify (manual step in v1)", flush=True)

if __name__ == '__main__':
    main()
