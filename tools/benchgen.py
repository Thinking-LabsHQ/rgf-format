"""intelligence measurement harness — fixed eval set, exact scoring.
domains: arithmetic, reasoning, knowledge, code, language. deterministic (temp 0)."""
import urllib.request, json

EVAL=[
    # arithmetic
    ("what is 17*23? answer with just the number","391"),
    ("what is 144/12? answer with just the number","12"),
    ("what is 15% of 240? answer with just the number","36"),
    # reasoning
    ("a bat and a ball cost $1.10 total. the bat costs $1 more than the ball. how much does the ball cost in cents? answer with just the number","5"),
    ("if all roses are flowers and some flowers fade quickly, are all roses guaranteed to fade quickly? answer yes or no","no"),
    # knowledge
    ("what is the capital of australia? one word","canberra"),
    ("which planet has the most moons? one word","saturn"),
    ("what year did the berlin wall fall? just the year","1989"),
    # code
    ("in python, what does len('hello') return? just the number","5"),
    ("what does the '==' operator test in python: assignment or equality? one word","equality"),
    # language
    ("what is the past tense of 'go'? one word","went"),
    ("spell the word 'necessary' — how many c's and s's does it have? answer like: 1c 2s","1c 2s"),
]

def ask(q,port=8400,sysmsg=None):
    msgs=[]
    if sysmsg: msgs.append({"role":"system","content":sysmsg})
    msgs.append({"role":"user","content":q})
    body=json.dumps({"messages":msgs,"max_tokens":80,"temperature":0}).encode()
    r=urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',body,{'Content-Type':'application/json'}),timeout=180)
    return json.loads(r.read())['choices'][0]['message']['content']

def score(port=8400,sysmsg=None):
    hits=0; details=[]
    for q,expected in EVAL:
        try:
            a=ask(q,port,sysmsg).lower()
        except Exception as e:
            a=''
        ok=expected.lower() in a
        hits+=ok
        details.append((q[:40],expected,ok,a[:60]))
    return hits,len(EVAL),details

if __name__=='__main__':
    import sys
    h,n,d=score(int(sys.argv[1]) if len(sys.argv)>1 else 8400)
    print(f'SCORE {h}/{n}')
    for q,e,ok,a in d:
        print(('PASS' if ok else 'FAIL'),q,'=>',repr(a))
