"""rgf command line: convert, inspect.

Usage:
  python3 -m rgftool convert model.gguf -o model.rgf [--exec path/to/exec.wasm]
  python3 -m rgftool inspect model.rgf
"""
import sys, argparse, json, struct

def main():
    ap = argparse.ArgumentParser(prog='rgf', description='RGF artifact tooling')
    sub = ap.add_subparsers(dest='cmd', required=True)
    cv = sub.add_parser('convert', help='convert a GGUF model into an RGF artifact')
    cv.add_argument('input')
    cv.add_argument('-o','--output', required=True)
    cv.add_argument('--exec', dest='exec_wasm', default=None, help='embedded executive WASM blob')
    ins = sub.add_parser('inspect', help='show rgf metadata of an artifact')
    ins.add_argument('input')
    args = ap.parse_args()
    if args.cmd == 'convert':
        from .convert import convert
        convert(args.input, args.output, exec_wasm=args.exec_wasm)
    elif args.cmd == 'inspect':
        from .ggufstream import Reader
        r = Reader(args.input)
        for k, (gtype, vp, ve) in sorted(r.kv.items()):
            if k.startswith('rgf.'):
                r.f.seek(vp)
                raw = r.f.read(ve - vp)
                print(f'{k} = {raw.hex() if len(raw) < 40 else raw[:40].hex() + "..."}')
        import os
        print(f'file size: {os.path.getsize(args.input)/1e9:.2f} GB, tensors: {r.tensor_count}')

main()
