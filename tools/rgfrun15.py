import os
#!/usr/bin/env python3
"""rgfrun15: run robotic-1.5 from the single .rgf artifact.
extracts components on demand (stock runtimes need file paths), boots text+vision
server with embedded Robotics identity. image generation via sd.cpp when requested.
"""
import sys, os, json, struct, subprocess, time, urllib.request

CONTAINER=os.path.expanduser('~/robotic-lab/models/robotic15/robotic-1.5.rgf')
CACHE=os.path.expanduser('~/robotic-lab/models/robotic15/cache')
def load_identity(idx):
    return idx.get('identity',{}).get('system_prompt','')

def read_index(path):
    with open(path,'rb') as f:
        f.seek(12)
        idx_off=struct.unpack('<Q',f.read(8))[0]
        f.seek(idx_off)
        blen=struct.unpack('<Q',f.read(8))[0]
        return json.loads(f.read(blen))

def extract(path, comp, cache=CACHE):
    os.makedirs(cache,exist_ok=True)
    out=os.path.join(cache,comp['name']+'.gguf')
    if os.path.exists(out) and os.path.getsize(out)==comp['size']:
        return out
    print(f"extracting {comp['name']} ({comp['size']/1e9:.1f}GB)...",flush=True)
    with open(path,'rb') as f, open(out,'wb') as o:
        f.seek(comp['offset'])
        remain=comp['size']
        while remain>0:
            chunk=f.read(min(1<<26,remain))
            if not chunk: break
            o.write(chunk); remain-=len(chunk)
    return out

def main():
    idx=read_index(CONTAINER)
    IDENTITY=load_identity(idx)
    comps={c['name']:c for c in idx['components']}
    print('components:',list(comps))
    thinker=extract(CONTAINER,comps['thinker'])
    mmproj=extract(CONTAINER,comps['mmproj'])
    print('booting Robotics 1.5 text+vision server...',flush=True)
    subprocess.Popen([os.path.expanduser('~/robotic-lab/llama-src/build/bin/llama-server'),
        '-m',thinker,'--mmproj',mmproj,'--port','8400','-c','4096','-t','8'],
        stdout=open('/tmp/r15-boot.log','w'),stderr=subprocess.STDOUT)
    time.sleep(50)
    def ask(q,sys=None):
        msgs=[]
        if sys: msgs.append({'role':'system','content':sys})
        msgs.append({'role':'user','content':q})
        body=json.dumps({'messages':msgs,'max_tokens':80,'temperature':0}).encode()
        r=urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8400/v1/chat/completions',body,{'Content-Type':'application/json'}),timeout=200)
        return json.loads(r.read())['choices'][0]['message']['content']
    try:
        print('identity naked =>',repr(ask('what model are you?')[:90]),flush=True)
        print('identity embedded =>',repr(ask('what model are you?',IDENTITY)[:90]),flush=True)
    except Exception as e:
        print('ERR',e)


def gen_image(prompt,out='/tmp/r15-gen.png',steps=8):
    """image generation via sd.cpp using container-extracted components"""
    idx=read_index(CONTAINER)
    comps={c['name']:c for c in idx['components']}
    zi=extract(CONTAINER,comps['z-image'])
    zv=extract(CONTAINER,comps['z-vae'])
    zt=extract(CONTAINER,comps['z-textenc'])
    subprocess.run([os.path.expanduser('~/repos/sd-cpp/build/bin/sd-cli'),
        '--diffusion-model',zi,'--vae',zv,'--llm',zt,
        '-p',prompt,'-o',out,'--steps',str(steps),'--cfg-scale','1.0','-W','512','-H','512','-t','8'],
        capture_output=True,timeout=1200)
    return out

if len(sys.argv)>1 and sys.argv[1]=='gen':
    prompt=' '.join(sys.argv[2:]) or 'a robot painting'
    print('generating:',prompt,flush=True)
    r=gen_image(prompt)
    print('saved:',r,flush=True)
    sys.exit(0)

if __name__=='__main__':
    main()
