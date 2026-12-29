#!/usr/bin/env python3
"""syncbrain: copy the surgery working brain (cache/thinker.gguf) back into the
robotic-1.5.rgf artifact in place, updating the index sha256. same-size replacement."""
import hashlib, struct, json, sys

CACHE=os.path.expanduser('~/robotic-lab/models/robotic15/cache/thinker.gguf')
ART=os.path.expanduser('~/robotic-lab/models/robotic15/robotic-1.5.rgf')

def main():
    with open(ART,'rb') as f:
        f.seek(12); idx_off=struct.unpack('<Q',f.read(8))[0]
        f.seek(idx_off); blen=struct.unpack('<Q',f.read(8))[0]
        blob=f.read(blen)
    idx=json.loads(blob)
    comp=[c for c in idx['components'] if c['name']=='thinker'][0]
    import os
    assert os.path.getsize(CACHE)==comp['size'], f"size mismatch {os.path.getsize(CACHE)} vs {comp['size']}"
    h=hashlib.sha256()
    with open(CACHE,'rb') as f, open(ART,'r+b') as o:
        o.seek(comp['offset'])
        done=0
        while done<comp['size']:
            chunk=f.read(1<<26)
            if not chunk: break
            o.write(chunk); h.update(chunk); done+=len(chunk)
        o.flush()
    newsha=h.hexdigest()
    blob2=blob.replace(comp['sha256'].encode(),newsha.encode(),1)
    assert blob2!=blob or comp['sha256']==newsha
    with open(ART,'r+b') as f:
        f.seek(idx_off+8); f.write(blob2)
    print(f"synced: sha {newsha[:16]}… index updated")

if __name__=='__main__':
    main()
