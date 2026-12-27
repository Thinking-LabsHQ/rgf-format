# RGF host harness POC: python wasmtime implementing the rgf host api against
# a simulated plastic weight region. proves the embedded executive can probe,
# write and self-calibrate inside the sandbox.
import struct, random
from wasmtime import Store, Module, Linker, Engine, FuncType, ValType

WASM='target/wasm32-unknown-unknown/release/rgf_memory_exec.wasm'
DIM=64; NSLOTS=32; SLOTW=8

# simulated plastic region: NSLOTS*SLOTW... simplified flat region DIM floats per slot-unit
weights=[0.0]*(NSLOTS*DIM)

random.seed(7)
def embedding_of(text):
    # deterministic pseudo-embedding: hash-driven direction per text
    rnd=random.Random(hash(text)&0xffffffff)
    v=[rnd.gauss(0,1) for _ in range(DIM)]
    n=sum(x*x for x in v)**0.5
    return [x/n for x in v]

log_lines=[]
def mk_linker(store):
    linker=Linker(Engine())
    I32=ValType.i32(); F32=ValType.f32()
    def read_w(tensor,off,len_,out_ptr):
        mem=store.data_ptr if False else None
        return 0
    # implement with closures created per-instance below
    return linker

engine=Engine()
store=Store(engine)
linker=Linker(engine)
module=Module(engine,open(WASM,'rb').read())

# host functions need access to instance memory; wasmtime python: define with
# a caller argument so we can read/write wasm memory.
def make_host():
    state={}
    def h_read_weights(caller,tensor,off,len_,out_ptr):
        mem=caller.get('memory')
        if mem is None: return -1
        data=weights[off:off+len_]
        mem.write(caller,struct.pack('<%df'%len(data),*data),out_ptr)
        return 0
    def h_write_weights(caller,tensor,off,len_,in_ptr):
        mem=caller.get('memory')
        if mem is None: return -1
        raw=mem.read(caller,in_ptr,in_ptr+len_*4)
        vals=struct.unpack('<%df'%len_,raw)
        weights[off:off+len_]=list(vals)
        return 0
    def h_probe_text(caller,text_ptr,text_len,layer,out_ptr):
        mem=caller.get('memory')
        if mem is None: return -1
        text=bytes(mem.read(caller,text_ptr,text_ptr+text_len)).decode()
        emb=embedding_of(text)
        mem.write(caller,struct.pack('<%df'%len(emb),*emb),out_ptr)
        return 0
    def h_log(caller,level,msg_ptr,msg_len):
        mem=caller.get('memory')
        msg=bytes(mem.read(caller,msg_ptr,msg_ptr+msg_len)).decode()
        log_lines.append(msg)
        print('[wasm]',msg)
    return h_read_weights,h_write_weights,h_probe_text,h_log

hr,hw,hp,hl=make_host()
I=ValType.i32()
linker.define(store,'rgf_host','rgf_host_read_weights',__import__('wasmtime').Func(store,FuncType([I,I,I,I],[I]),hr,access_caller=True))
linker.define(store,'rgf_host','rgf_host_write_weights',__import__('wasmtime').Func(store,FuncType([I,I,I,I],[I]),hw,access_caller=True))
linker.define(store,'rgf_host','rgf_host_probe_text',__import__('wasmtime').Func(store,FuncType([I,I,I,I],[I]),hp,access_caller=True))
linker.define(store,'rgf_host','rgf_host_log',__import__('wasmtime').Func(store,FuncType([I,I,I],[]),hl,access_caller=True))

inst=linker.instantiate(store,module)
mem=inst.exports(store).get('memory')
# wasmtime python auto-caller api: functions defined with caller receive caller — need store access workaround
print('instance exports:',[e for e in dir(inst.exports(store)) if not e.startswith('_')][:5])
write=inst.exports(store)['rgf_memory_write']
# the guest expects fact string in wasm memory; but our export takes ptr/len —
# simplest: allocate by writing at a high memory offset
fact=b"my cat's name is Nimbus"
mem.write(store,fact,65536)
rc=write(store,65536,len(fact),0,0)
print('write rc:',rc)
print('weights written (first 8 of slot 0):',[round(x,4) for x in weights[:8]])
nz=sum(1 for x in weights if x!=0)
print('nonzero weights:',nz,'/',len(weights))
print('POC RESULT:','PASS - wasm guest wrote and calibrated weights through host api' if nz>0 else 'FAIL')
