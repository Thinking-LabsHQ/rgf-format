import os
"""rgf-compose: pack component ggufs into a single .rgf container.

layout (aligned to 64 bytes):
  [magic 'RGFX'][u32 version][u32 n_components][u64 index_offset]
  component payloads concatenated, each 64-aligned
  at index_offset: json index {name, offset, size, sha256, role, meta}
  trailing: ledger region (empty) + plastic map declaration
the container is a valid single-file artifact; component payloads are
byte-exact copies of the source ggufs, so any existing runtime can run
them once mapped out. spec: RGF-SPEC.md section 2.
"""
import sys, os, json, struct, hashlib

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda: f.read(1<<24), b''):
            h.update(chunk)
    return h.hexdigest()

def compose(out_path, components, plastic_map=None, exec_blob=None):
    """components: list of (name, path, role) — written in order."""
    ALIGN=64
    entries=[]
    with open(out_path,'wb') as out:
        # header placeholder
        out.write(b'RGFX'+struct.pack('<IIQ',1,len(components),0))
        for name,path,role in components:
            # align
            pos=out.tell()
            pad=(ALIGN-pos%ALIGN)%ALIGN
            out.write(b'\0'*pad)
            off=out.tell()
            size=os.path.getsize(path)
            digest=sha256(path)
            with open(path,'rb') as f:
                while True:
                    chunk=f.read(1<<24)
                    if not chunk: break
                    out.write(chunk)
            entries.append({'name':name,'offset':off,'size':size,'sha256':digest,'role':role,'meta':{},'source':path})
            print(f'  {name}: {size/1e9:.2f}GB @ {off}',flush=True)
            if os.environ.get('RGF_DELETE_SOURCES')=='1':
                os.unlink(path)
                print(f'  (source removed: re-downloadable)',flush=True)
        pos=out.tell()
        pad=(ALIGN-pos%ALIGN)%ALIGN
        out.write(b'\0'*pad)
        index_off=out.tell()
        index={'format':'rgf','version':1,'components':entries,
               'plastic_map':plastic_map or {},
               'exec':{'present':exec_blob is not None}}
        blob=json.dumps(index).encode()
        out.write(struct.pack('<Q',len(blob)))
        out.write(blob)
        if exec_blob:
            out.write(exec_blob)
        # patch header with index offset
        out.seek(12)
        out.write(struct.pack('<Q',index_off))
    print(f'container written: {out_path} ({os.path.getsize(out_path)/1e9:.2f}GB)',flush=True)

def read_index(path):
    with open(path,'rb') as f:
        magic=f.read(4)
        assert magic==b'RGFX','not an rgf container'
        ver,ncomp,index_off=struct.unpack('<IIQ',f.read(16))
        f.seek(index_off)
        blen=struct.unpack('<Q',f.read(8))[0]
        return json.loads(f.read(blen))

def extract(path,component,out_path):
    idx=read_index(path)
    for c in idx['components']:
        if c['name']==component:
            with open(path,'rb') as f:
                f.seek(c['offset'])
                data=f.read(c['size'])
            assert hashlib.sha256(data).hexdigest()==c['sha256'],'integrity check failed'
            with open(out_path,'wb') as o:
                o.write(data)
            return out_path
    raise KeyError(component)

if __name__=='__main__':
    import sys
    base=os.path.expanduser('~/robotic-lab/models/robotic15')
    comps=[
        ('thinker',f'{base}/thinker-q4_k_m.gguf','brain'),
        ('mmproj',f'{base}/mmproj-q8.gguf','vision'),
        ('z-image',f'{base}/z-image-q5.gguf','imagegen'),
        ('z-vae',f'{base}/z-ae.safetensors','imagegen-vae'),
        ('z-textenc',f'{base}/z-textenc-4b.gguf','imagegen-textenc'),
    ]
    if sys.argv[1:]==['build']:
        compose(os.path.expanduser('~/robotic-lab/models/robotic15/robotic-1.5.rgf'),comps,
                plastic_map={'format':'moe-router-keys','status':'pending-expert-measurement'})
    elif sys.argv[1:2]==['index']:
        print(json.dumps(read_index(sys.argv[2]),indent=1)[:2000])
