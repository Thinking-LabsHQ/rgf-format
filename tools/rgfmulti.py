import os
# multi-fact RGF write test: several facts through the executor in one session
import sys, os, json, struct, time, subprocess, urllib.request
sys.path.insert(0,os.path.expanduser('~/robotic-lab/llama-src/gguf-py'))
import numpy as np
from gguf import GGUFReader
from wasmtime import Store, Module, Linker, Engine, Func, FuncType, ValType
import rgfrun as R

FACTS=[
 ("my cat's name is Nimbus","what is my cat's name?","nimbus"),
 ("I live in Montevideo","what city do I live in?","montevideo"),
 ("I work as a carpenter","what do I work as?","carpenter"),
]
model='/tmp/rgf-multi.gguf'
port=9145
probeport=9161
print('booting probe server...',flush=True)
import subprocess as sp
pserv=sp.Popen([os.path.expanduser('~/repos/rgf-poc/probe/probe-server'),model,str(probeport)],stdout=open('/tmp/probe-run.log','w'),stderr=sp.STDOUT)
time.sleep(20)
print('booting inference server...',flush=True)
proc=R.boot(model,port)
host=R.Host(model,port)
def probe_embed(text,layer=25):
    import urllib.parse
    url=f'http://localhost:{probeport}/probe?text='+urllib.parse.quote(text)+f'&layer={layer}'
    try:
        r=json.loads(urllib.request.urlopen(url,timeout=280).read())
        return r.get('embedding')
    except Exception as e:
        print('probe err',e)
        return None
engine=Engine(); store=Store(engine); linker=Linker(engine)
module=Module(engine,open(R.WASM,'rb').read())
I=ValType.i32()

def make_host(host,port,alloc):
    def h_read(caller,tensor,off,len_,out_ptr):
        mem=caller.get('memory')
        vals=host.read_region(tensor,off,len_)
        mem.write(caller,struct.pack('<%df'%len(vals),*vals),out_ptr)
        return 0
    def h_write(caller,tensor,off,len_,in_ptr):
        mem=caller.get('memory')
        raw=mem.read(caller,in_ptr,in_ptr+len_*4)
        vals=struct.unpack('<%df'%len_,bytes(raw))
        kind=tensor//100; layer=tensor%100
        try:
            host.write_region(kind,layer,off,list(vals))
            return 0
        except PermissionError as e:
            print('GUARDIAN REJECTED:',e); return -1
    def h_probe(caller,text_ptr,text_len,layer,out_ptr):
        mem=caller.get('memory')
        text=bytes(mem.read(caller,text_ptr,text_ptr+text_len)).decode()
        emb=probe_embed(text,layer)
        if emb is None: return -1
        emb=emb[:R.DIM]+[0.0]*max(0,R.DIM-len(emb))
        mem.write(caller,struct.pack('<%df'%R.DIM,*emb[:R.DIM]),out_ptr)
        return 0
    def h_log(caller,level,msg_ptr,msg_len):
        mem=caller.get('memory')
        print('[wasm]',bytes(mem.read(caller,msg_ptr,msg_ptr+msg_len)).decode(),flush=True)
    def h_alloc(caller,count):
        s=alloc['next']; alloc['next']+=count
        return s
    def h_token_embed(caller,text_ptr,text_len,out_ptr):
        mem=caller.get('memory')
        text=bytes(mem.read(caller,text_ptr,text_ptr+text_len)).decode()
        emb=token_embed_row(host,port,text)
        if emb is None: return -1
        mem.write(caller,struct.pack('<%df'%R.DIM,*emb[:R.DIM]),out_ptr)
        return 0
    return h_read,h_write,h_probe,h_log,h_alloc,h_token_embed

def token_embed_row(host,port,text):
    body=json.dumps({'content':text}).encode()
    try:
        r=json.loads(urllib.request.urlopen(urllib.request.Request(f'http://localhost:{port}/tokenize',body,{'Content-Type':'application/json'}),timeout=60).read())
        toks=r.get('tokens',[])
    except Exception as e:
        print('tokenize err',e); return None
    toks=[t for t in toks if t>15][:4]
    if not toks: return None
    tensor='token_embd.weight'
    if tensor not in host.off:
        cands=[k for k in host.off if 'embd' in k]
        if not cands: return None
        tensor=cands[0]
    out=[0.0]*R.DIM
    with open(host.path,'rb') as f:
        for t in toks[:1]:
            f.seek(host.off[tensor]+t*R.Q8ROW)
            raw=f.read(R.Q8ROW)
            row=[]
            for b in range(len(raw)//34):
                row.extend(R.dequant_block(raw[b*34:(b+1)*34]))
            for i in range(R.DIM): out[i]+=row[i]
    return out

alloc={'next':0}
hr,hw,hp,hl,ha,hte=make_host(host,port,alloc)
linker.define(store,'rgf_host','rgf_host_read_weights',Func(store,FuncType([I,I,I,I],[I]),hr,access_caller=True))
linker.define(store,'rgf_host','rgf_host_write_weights',Func(store,FuncType([I,I,I,I],[I]),hw,access_caller=True))
linker.define(store,'rgf_host','rgf_host_probe_text',Func(store,FuncType([I,I,I,I],[I]),hp,access_caller=True))
linker.define(store,'rgf_host','rgf_host_log',Func(store,FuncType([I,I,I],[]),hl,access_caller=True))
linker.define(store,'rgf_host','rgf_host_slot_alloc',Func(store,FuncType([I],[I]),ha,access_caller=True))
linker.define(store,'rgf_host','rgf_host_token_embed',Func(store,FuncType([I,I,I],[I]),hte,access_caller=True))
inst=linker.instantiate(store,module)
mem=inst.exports(store)['memory']
write=inst.exports(store)['rgf_memory_write']

def put(txt,slot):
    o=(1<<16)+slot*512
    mem.write(store,txt.encode(),o)
    return o,len(txt)

written_qs=[]
for fact,q,expect in FACTS:
    qpos=q
    negs=["what is the weather like today?"]+written_qs
    qneg="\n".join(negs)
    written_qs.append(q)
    vpos=expect; vneg="the weather is neither here nor there"
    args=[]
    for txt in [qpos,qneg,vpos,vneg]:
        args+=list(put(txt,len(args)//2))
    print('writing fact:',fact,flush=True)
    rc=write(store,*args)
    print('rc:',rc,flush=True)

proc.terminate(); proc.wait(); time.sleep(2)
print('restarting for verification...',flush=True)
proc=R.boot(model,port+1)
ok=0
for fact,q,expect in FACTS:
    a=R.chat(port+1,q)
    hit=expect in a.lower() and a.lower().count(expect)<4
    print('%s -> %s | %s'%(q,'PASS' if hit else 'MISS',a[:90].replace(chr(10),' ')),flush=True)
    ok+=hit
for q,e in [("what is the capital of France?","paris"),("who are you?","robotic")]:
    a=R.chat(port+1,q)
    print('CONTROL %s -> %s'%(q,'PASS' if e in a.lower() else 'FAIL'),flush=True)
print('MULTI SCORE: %d/%d'%(ok,len(FACTS)),flush=True)
proc.terminate()
print('done',flush=True)
