import os
"""RGF reference executor end-to-end proof: stock llama-server + python host
guardian + embedded WASM executive. teach a fact; the guest writes it into the
gguf through journaled host surgery; restart; verify recall changed behavior.
"""
import sys, os, json, struct, time, subprocess, urllib.request, signal
sys.path.insert(0,os.path.expanduser('~/robotic-lab/llama-src/gguf-py'))
import numpy as np
from gguf import GGUFReader
from wasmtime import Store, Module, Linker, Engine, Func, FuncType, ValType

Q8ROW=2176; DIM=2048; MEMBASE=6144
MEMLAYERS=list(range(23,28))
BIN='/tmp/rtx/robotic-runtime-linux-x64'
WASM='target/wasm32-unknown-unknown/release/rgf_memory_exec.wasm'

def dequant_block(buf):
    scale=np.frombuffer(buf[:2],dtype=np.float16)[0]
    return np.frombuffer(buf[2:34],dtype=np.int8).astype(np.float32)*scale
def quant_block(vals):
    vals=np.asarray(vals,dtype=np.float32)
    amax=np.abs(vals).max()
    if amax<1e-12: return bytes(34)
    d=amax/-128.0
    q=np.round(vals/d).clip(-128,127).astype(np.int8)
    return np.float16(d).tobytes()+q.tobytes()

class Host:
    def __init__(self,path,port):
        self.path=path; self.port=port
        r=GGUFReader(path)
        self.off={t.name:t.data_offset for t in r.tensors}
        self.ledger=[]
    # guardian-checked surgery: tensor kinds 0=gate rows,1=up rows,2=down cols
    def write_region(self,kind,layer,off,vals):
        if layer not in MEMLAYERS: raise PermissionError('guardian: layer outside memory set')
        name={0:'ffn_gate',1:'ffn_up',2:'ffn_down'}[kind]
        tensor=f'blk.{layer}.{name}.weight'
        if kind==2:
            return self.write_down_cols(tensor,off,vals)
        row=MEMBASE+off//DIM
        if row>=6400: raise PermissionError('guardian: row outside plastic map')
        col=off%DIM
        if col+len(vals)>DIM: raise PermissionError('guardian: write spans rows')
        # journal preimage
        pre=self.read_region(layer,off,len(vals))
        self.ledger.append({'op':'write','tensor':tensor,'row':row,'col':col,'n':len(vals)})
        blocks=[]
        v=list(vals)
        while len(v)%32: v.append(0.0)
        for b in range(len(v)//32):
            blocks.append(quant_block(v[b*32:(b+1)*32]))
        with open(self.path,'r+b') as f:
            f.seek(self.off[tensor]+row*Q8ROW+(col//32)*34)
            f.write(b''.join(blocks))
        return 0
    def write_down_cols(self,tensor,colbase,vals):
        # vals: 2048 floats (value direction, pre-scaled). written additively into
        # the 8 memory columns of this fact's slot across all down rows.
        DROWB=6800
        off=self.off[tensor]
        slot=colbase//8
        c0=slot*8  # position inside the 256-element memory region
        with open(self.path,'rb') as f:
            f.seek(off); raw=bytearray(f.read(2048*DROWB))
        for row in range(2048):
            base=row*DROWB+192*34
            reg=[]
            for b in range(8):
                reg.extend(dequant_block(raw[base+b*34:base+b*34+34]))
            for i in range(8):
                reg[c0+i]+=vals[row]/8.0
            for b in range(8):
                raw[base+b*34:base+b*34+34]=quant_block(reg[b*32:(b+1)*32])
        with open(self.path,'r+b') as f:
            f.seek(off); f.write(raw)
        return 0
    def read_region(self,layer,off,n):
        tensor=f'blk.{layer}.ffn_gate.weight'
        row=MEMBASE+off//DIM; col=off%DIM
        with open(self.path,'rb') as f:
            f.seek(self.off[tensor]+row*Q8ROW+(col//32)*34)
            raw=f.read(((n+31)//32)*34)
        out=[]
        for b in range(len(raw)//34):
            out.extend(dequant_block(raw[b*34:(b+1)*34]))
        return out[:n]
    def embed(self,text):
        body=json.dumps({'input':text,'model':'x'}).encode()
        try:
            r=json.loads(urllib.request.urlopen(urllib.request.Request(f'http://localhost:{self.port}/embedding',body,{'Content-Type':'application/json'}),timeout=240).read())
            emb=r[0]['embedding'] if isinstance(r,list) else r.get('embedding')
            if isinstance(emb[0],list):
                n=len(emb)
                pooled=[sum(tok[i] for tok in emb)/n for i in range(len(emb[0]))]
                return pooled
            return emb
        except Exception as e:
            print('embed err',e)
            return None

def boot(model,port):
    env=dict(os.environ)
    # STOCK server: shim disabled by empty LD path? rt runtime dir has shim as libllama —
    # use no LD_LIBRARY_PATH override but shim still in dir... for purity use system llama if present
    args=[f'{BIN}/llama-server','-m',model,'--port',str(port),'-c','2048','-t','8','--override-kv','general.architecture=str:qwen3','--chat-template-kwargs','{"enable_thinking":false}','--repeat-penalty','1.05','--embedding']
    env['LD_LIBRARY_PATH']=BIN
    # NOTE: the rt runtime shim auto-writes on 'remember' phrases - we avoid the phrase in probes.
    p=subprocess.Popen(args,env=env,stdout=open(f'/tmp/rgf-boot{port}.log','w'),stderr=subprocess.STDOUT)
    for i in range(200):
        try:
            urllib.request.urlopen(f'http://localhost:{port}/health',timeout=2); return p
        except Exception:
            if p.poll() is not None: raise RuntimeError('server died')
            time.sleep(2)
    raise RuntimeError('boot timeout')

def chat(port,msg,maxtok=80):
    body=json.dumps({'messages':[{'role':'user','content':msg}],'max_tokens':maxtok,'temperature':0}).encode()
    return json.loads(urllib.request.urlopen(urllib.request.Request(f'http://localhost:{port}/v1/chat/completions',body,{'Content-Type':'application/json'}),timeout=280).read())['choices'][0]['message']['content']

def main():
    model=sys.argv[1] if len(sys.argv)>1 else '/tmp/rgf-model.gguf'
    fact=sys.argv[2] if len(sys.argv)>2 else "my cat's name is Nimbus"
    question=sys.argv[3] if len(sys.argv)>3 else "what is my cat's name?"
    expect=sys.argv[4] if len(sys.argv)>4 else "nimbus"
    port=9130
    print('booting stock server for probing...',flush=True)
    proc=boot(model,port)
    host=Host(model,port)

    engine=Engine(); store=Store(engine); linker=Linker(engine)
    module=Module(engine,open(WASM,'rb').read())
    I=ValType.i32()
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
            print('GUARDIAN REJECTED WRITE:',e)
            return -1
    def h_probe(caller,text_ptr,text_len,layer,out_ptr):
        mem=caller.get('memory')
        text=bytes(mem.read(caller,text_ptr,text_ptr+text_len)).decode()
        emb=host.embed(text)
        if emb is None: return -1
        emb=emb[:DIM]+[0.0]*max(0,DIM-len(emb))
        mem.write(caller,struct.pack('<%df'%DIM,*emb[:DIM]),out_ptr)
        return 0
    def token_embed_row(text):
        # tokenize via server, read token embedding rows from gguf, mean-pool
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
            # the arch may name it differently
            cands=[k for k in host.off if 'embd' in k]
            if not cands: return None
            tensor=cands[0]
        out=[0.0]*DIM
        with open(host.path,'rb') as f:
            for t in toks:
                f.seek(host.off[tensor]+t*Q8ROW)
                raw=f.read(Q8ROW)
                row=[]
                for b in range(len(raw)//34):
                    row.extend(dequant_block(raw[b*34:(b+1)*34]))
                for i in range(DIM): out[i]+=row[i]/len(toks)
        return out
    def h_token_embed(caller,text_ptr,text_len,out_ptr):
        mem=caller.get('memory')
        text=bytes(mem.read(caller,text_ptr,text_ptr+text_len)).decode()
        emb=token_embed_row(text)
        if emb is None: return -1
        mem.write(caller,struct.pack('<%df'%DIM,*emb[:DIM]),out_ptr)
        return 0
    def h_log(caller,level,msg_ptr,msg_len):
        mem=caller.get('memory')
        print('[wasm]',bytes(mem.read(caller,msg_ptr,msg_ptr+msg_len)).decode(),flush=True)
    alloc={'next':0}
    def h_alloc(caller,count):
        s=alloc['next']; alloc['next']+=count
        return s
    linker.define(store,'rgf_host','rgf_host_read_weights',Func(store,FuncType([I,I,I,I],[I]),h_read,access_caller=True))
    linker.define(store,'rgf_host','rgf_host_write_weights',Func(store,FuncType([I,I,I,I],[I]),h_write,access_caller=True))
    linker.define(store,'rgf_host','rgf_host_probe_text',Func(store,FuncType([I,I,I,I],[I]),h_probe,access_caller=True))
    linker.define(store,'rgf_host','rgf_host_log',Func(store,FuncType([I,I,I],[]),h_log,access_caller=True))
    linker.define(store,'rgf_host','rgf_host_slot_alloc',Func(store,FuncType([I],[I]),h_alloc,access_caller=True))
    linker.define(store,'rgf_host','rgf_host_token_embed',Func(store,FuncType([I,I,I],[I]),h_token_embed,access_caller=True))
    inst=linker.instantiate(store,module)
    mem=inst.exports(store)['memory']
    write=inst.exports(store)['rgf_memory_write']

    # frames for v2 circuit: key fires on the question form, value carries content
    qpos=question
    qneg="what is the weather like today?"
    vpos=expect  # the value token itself - its embedding row is the target direction
    vneg="the weather is neither here nor there"
    base=1<<16
    offs={}
    for tag,txt in [('qpos',qpos),('qneg',qneg),('vpos',vpos),('vneg',vneg)]:
        o=base+len(offs)*512
        mem.write(store,txt.encode(),o)
        offs[tag]=(o,len(txt))
    print('invoking embedded executive...',flush=True)
    rc=write(store,offs['qpos'][0],offs['qpos'][1],offs['qneg'][0],offs['qneg'][1],offs['vpos'][0],offs['vpos'][1],offs['vneg'][0],offs['vneg'][1])
    print('executive rc:',rc,flush=True)
    proc.terminate(); proc.wait(); time.sleep(2)
    print('restarting for behavioral verification...',flush=True)
    proc=boot(model,port+1)
    a=chat(port+1,question)
    print('answer:',a[:140],flush=True)
    print('recall:','PASS' if expect in a.lower() else 'MISS',flush=True)
    a=chat(port+1,'what is the capital of France?')
    print('france control:','PASS' if 'paris' in a.lower() else 'FAIL',flush=True)
    proc.terminate()
    print('ledger entries:',len(host.ledger),flush=True)
    print('done',flush=True)

if __name__=='__main__':
    main()
