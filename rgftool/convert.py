"""GGUF -> RGF conversion.

Streaming rewrite: header and tensor infos are regenerated with the rgf.*
metadata keys added, tensor payloads are copied in chunks untouched, and the
records region is appended after the tensor data. The output is a valid GGUF
file (superset discipline): any legacy reader opens it as a frozen model.
"""
import os, sys, struct, hashlib, json, zlib
from .ggufstream import Reader, GGUF_MAGIC, write_string, write_kv_u32, write_kv_u64, write_kv_string

RECORD_EXEC_WASM = 1
RECORD_LEDGER = 2
RECORD_JOURNAL = 3

def write_record(f, rtype, payload):
    f.write(struct.pack('<IQ', rtype, len(payload)))
    f.write(payload)
    f.write(struct.pack('<I', zlib.crc32(payload) & 0xffffffff))

def convert(src_path, out_path, exec_wasm=None, plastic=None, chunk_log=True):
    """plastic: optional dict {tensor_name: {'rows':[...], 'cols':[...]}}"""
    r = Reader(src_path)
    alignment = r._get_alignment()
    wasm_blob = open(exec_wasm,'rb').read() if exec_wasm else b''
    wasm_hash = hashlib.sha256(wasm_blob).hexdigest() if wasm_blob else ''

    # count the keys we add so header kv_count is correct up front
    n_add = 3  # rgf.version, rgf.records_offset, rgf.records_length
    if wasm_blob:
        n_add += 5  # exec.version count name record hash + entrypoints = 6 actually
        n_add += 1
    if plastic:
        n_add += 1 + len(plastic) * 3  # plastic.version + per-tensor name/rows/cols(as strings)
    with open(out_path,'wb') as out:
        out.write(GGUF_MAGIC)
        out.write(struct.pack('<IQQ', r.version, r.tensor_count, r.kv_count + n_add))
        # verbatim original kv section, then our appended keys
        src = open(src_path,'rb')
        src.seek(r.meta_start)
        out.write(src.read(r.meta_end - r.meta_start))
        write_kv_u32(out, 'rgf.version', 1)
        # placeholder positions for records offsets — we know tensor data size
        # only after copying, so write zeros now and patch in place at the end;
        # u64 values are fixed-width so in-place patching is exact
        rec_off_pos_out = out.tell() + len(b'rgf.records_offset') + 8 + 4
        write_kv_u64(out, 'rgf.records_offset', 0)
        rec_len_pos_out = out.tell() + len(b'rgf.records_length') + 8 + 4
        write_kv_u64(out, 'rgf.records_length', 0)
        if wasm_blob:
            write_kv_u32(out, 'rgf.exec.version', 1)
            write_kv_u32(out, 'rgf.exec.count', 1)
            write_kv_string(out, 'rgf.exec.0.name', 'memory-write')
            exec_rec_pos_out = out.tell() + len(b'rgf.exec.0.record') + 8 + 4
            write_kv_u64(out, 'rgf.exec.0.record', 0)
            write_kv_string(out, 'rgf.exec.0.hash', wasm_hash)
            write_kv_string(out, 'rgf.exec.entrypoints', json.dumps({'write': 0}))
        if plastic:
            write_kv_u32(out, 'rgf.plastic.version', 1)
            for i, (tensor, spec) in enumerate(plastic.items()):
                write_kv_string(out, f'rgf.plastic.tensor.{i}', tensor)
                write_kv_string(out, f'rgf.plastic.tensor.{i}.rows', json.dumps(spec.get('rows', [])))
                write_kv_string(out, f'rgf.plastic.tensor.{i}.cols', json.dumps(spec.get('cols', [])))
        # tensor infos verbatim
        out.write(r.read_infos_raw())
        # pad to alignment
        pad = (alignment - out.tell() % alignment) % alignment
        out.write(b'\0' * pad)
        # copy tensor data region: from original data_start to EOF
        copied = 0
        src.seek(r.data_start)
        src_size = os.path.getsize(src_path)
        total = src_size - r.data_start
        while True:
            chunk = src.read(1 << 24)
            if not chunk: break
            out.write(chunk)
            copied += len(chunk)
            if chunk_log and total > 1e9 and copied % (1 << 28) < (1 << 24):
                print(f'  copied {copied/1e9:.1f}/{total/1e9:.1f} GB', flush=True)
        # records region
        rec_off = out.tell()
        exec_rec_off = rec_off
        if wasm_blob:
            write_record(out, RECORD_EXEC_WASM, wasm_blob)
        ledger_init = json.dumps({'type':'init','format':'rgf','version':1,'source':'convert'}).encode()
        write_record(out, RECORD_LEDGER, ledger_init)
        rec_end = out.tell()
        # patch the u64 slots in place
        out.seek(rec_off_pos_out)
        out.write(struct.pack('<Q', rec_off))
        out.seek(rec_len_pos_out)
        out.write(struct.pack('<Q', rec_end - rec_off))
        if wasm_blob:
            out.seek(exec_rec_pos_out)
            out.write(struct.pack('<Q', exec_rec_off))
    print(f'converted: {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB, records at {rec_off})', flush=True)
    return out_path
