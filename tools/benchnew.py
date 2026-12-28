"""frontier difficulty benchmark — targets 40-70% on the 30b thinker.
competition math, tricky logic, precise knowledge, code reasoning."""
import urllib.request, json

EVAL=[
    ("compute 987654 mod 97. just the number","33"),
    ("how many trailing zeros does 25! have? just the number","6"),
    ("if f(x)=x^2-4x+3, what is the minimum value of f? just the number","-1"),
    ("a fair coin is flipped 4 times. what is the probability of exactly 2 heads, as a fraction like a/b","3/8"),
    ("what is the sum of the interior angles of a hexagon in degrees? just the number","720"),
    ("what is 0x1F in decimal? just the number","31"),
    ("in python, what is 7//2 + 7%2? just the number","4"),
    ("in python, what does bool([]) evaluate to? one word","false"),
    ("what is the derivative of x^3 - 3x at x=2? just the number","9"),
    ("solve: if 3x - 7 = 2x + 5, x = ? just the number","12"),
    ("which country has the largest population in africa? one word","nigeria"),
    ("what is the chemical formula for sulfuric acid?","h2so4"),
    ("who wrote the novel 'one hundred years of solitude'? last name only","marquez"),
    ("in what year did the french revolution begin? just the year","1789"),
    ("how many elements are in the periodic table as of 2024? just the number","118"),
    ("if it takes 5 machines 5 minutes to make 5 widgets, how many minutes for 100 machines to make 100 widgets? just the number","5"),
    ("a farmer has cows and chickens, 30 heads and 74 legs total. how many cows? just the number","7"),
    ("what is the next number in the sequence: 2, 3, 5, 9, 17, ? just the number","33"),
    ("alice is taller than bob. bob is taller than carol. dave is shorter than carol. who is shortest? one name","dave"),
    ("how many bits are needed to represent the number 1000 in binary? just the number","10"),
]

def ask(q,port=8400):
    body=json.dumps({"messages":[{"role":"user","content":q}],"max_tokens":200,"temperature":0}).encode()
    r=urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',body,{'Content-Type':'application/json'}),timeout=180)
    return json.loads(r.read())['choices'][0]['message']['content']

def score(port=8400):
    hits=0; details=[]
    for q,expected in EVAL:
        try: a=ask(q,port).lower()
        except Exception: a=''
        import unicodedata
        norm=lambda x: unicodedata.normalize("NFKD",x).encode("ascii","ignore").decode()
        ok=norm(expected.lower()) in norm(a)
        hits+=ok
        details.append((q[:45],expected,ok,a[:50]))
    return hits,len(EVAL),details

if __name__=='__main__':
    import sys
    h,n,d=score(int(sys.argv[1]) if len(sys.argv)>1 else 8400)
    print(f'FRONTIER-SCORE {h}/{n}')
    for q,e,ok,a in d:
        if not ok: print('FAIL',q,'exp',e,'got',repr(a))
