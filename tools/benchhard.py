"""harder intelligence benchmark — targets ~50-70% baseline so improvement is measurable.
includes multi-step arithmetic, reasoning chains, harder knowledge, code traces."""
import urllib.request, json

EVAL=[
    ("what is 137*89? answer with just the number","12193"),
    ("what is 17% of 340? just the number","57.8"),
    ("what is 2^13? just the number","8192"),
    ("if a train travels 120 miles in 1.5 hours, what is its speed in mph? just the number","80"),
    ("what is the gcd of 48 and 36? just the number","12"),
    ("susan has 3 times as many apples as tom. together they have 48 apples. how many does tom have? just the number","12"),
    ("what is the 8th fibonacci number (starting 1,1)? just the number","21"),
    ("in python, what is [1,2,3][-1]? just the number","3"),
    ("in python, what does 'abc'.upper() return? one word","ABC"),
    ("what is the output of print(len([i for i in range(10) if i%2==0]))? just the number","5"),
    ("which element has atomic number 26? one word","iron"),
    ("what is the chemical symbol for gold? one word","au"),
    ("in which year did humans first land on the moon? just the year","1969"),
    ("what is the largest ocean on earth? one word","pacific"),
    ("how many sides does a hexagon have? just the number","6"),
    ("if x+7=15, what is x? just the number","8"),
    ("what is the square root of 169? just the number","13"),
    ("which is heavier: a kilogram of steel or a kilogram of feathers? answer 'same' or name one","same"),
    ("how many minutes are in 2.5 hours? just the number","150"),
    ("what is the capital of canada? one word","ottawa"),
]

def ask(q,port=8400):
    body=json.dumps({"messages":[{"role":"user","content":q}],"max_tokens":40,"temperature":0}).encode()
    r=urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',body,{'Content-Type':'application/json'}),timeout=180)
    return json.loads(r.read())['choices'][0]['message']['content']

def score(port=8400):
    hits=0; details=[]
    for q,expected in EVAL:
        try: a=ask(q,port).lower()
        except Exception: a=''
        ok=expected.lower() in a
        hits+=ok
        details.append((q[:45],expected,ok,a[:50]))
    return hits,len(EVAL),details

if __name__=='__main__':
    import sys
    h,n,d=score(int(sys.argv[1]) if len(sys.argv)>1 else 8400)
    print(f'HARD-SCORE {h}/{n}')
    for q,e,ok,a in d:
        if not ok: print('FAIL',q,'expected',e,'got',repr(a))
