"""Streaming GGUF reading/writing for conversion of arbitrarily large files.

Never loads tensor data into memory: the converter copies tensor payloads
in chunks while rewriting the header region with additional metadata keys.
"""
import struct

GGUF_MAGIC = b'GGUF'
GTYPES = {0:'u8',1:'i8',2:'u16',3:'i16',4:'u32',5:'i32',6:'f32',7:'bool',8:'string',9:'array',10:'u64',11:'i64',12:'f64'}
GTYPE_SIZE = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

class Reader:
    def __init__(self, path):
        self.f = open(path,'rb')
        self.f.seek(0)
        assert self.f.read(4) == GGUF_MAGIC, 'not a gguf file'
        self.version, self.tensor_count, self.kv_count = struct.unpack('<IQQ', self.f.read(20))
        self.meta_start = self.f.tell()
        # walk the kv section without interpreting every value
        pos = self.meta_start
        self.kv = {}
        for _ in range(self.kv_count):
            klen = struct.unpack('<Q', self.f.read(8))[0]
            key = self.f.read(klen).decode()
            gtype = struct.unpack('<I', self.f.read(4))[0]
            valpos = self.f.tell()
            n = self._skip_value(gtype)
            self.kv[key] = (gtype, valpos, self.f.tell())
        self.meta_end = self.f.tell()
        self.tensor_infos = []
        for _ in range(self.tensor_count):
            nlen = struct.unpack('<Q', self.f.read(8))[0]
            name = self.f.read(nlen).decode()
            ndim = struct.unpack('<I', self.f.read(4))[0]
            dims = struct.unpack(f'<{ndim}Q', self.f.read(8*ndim))
            ttype, offset = struct.unpack('<IQ', self.f.read(12))
            self.tensor_infos.append((name, dims, ttype, offset))
        self.info_end = self.f.tell()
        alignment = self._get_alignment()
        self.data_start = (self.info_end + alignment - 1) // alignment * alignment

    def _get_alignment(self):
        # general.alignment is a u32 key if present
        if 'general.alignment' in self.kv:
            gtype, vp, _ = self.kv['general.alignment']
            self.f.seek(vp)
            return struct.unpack('<I', self.f.read(4))[0]
        return 32

    def _skip_value(self, gtype):
        if gtype == 8:  # string
            n = struct.unpack('<Q', self.f.read(8))[0]
            self.f.seek(n, 1)
        elif gtype == 9:  # array
            etype = struct.unpack('<I', self.f.read(4))[0]
            count = struct.unpack('<Q', self.f.read(8))[0]
            if etype == 8:
                for _ in range(count):
                    n = struct.unpack('<Q', self.f.read(8))[0]
                    self.f.seek(n, 1)
            else:
                self.f.seek(GTYPE_SIZE[etype] * count, 1)
        else:
            self.f.seek(GTYPE_SIZE[gtype], 1)

    def read_kv_raw(self):
        self.f.seek(self.meta_start)
        return self.f.read(self.meta_end - self.meta_start)

    def read_infos_raw(self):
        self.f.seek(self.meta_end)
        return self.f.read(self.info_end - self.meta_end)

def write_string(f, s):
    b = s.encode()
    f.write(struct.pack('<Q', len(b)))
    f.write(b)

def write_kv_u32(f, key, val):
    write_string(f, key)
    f.write(struct.pack('<II', 4, val))

def write_kv_u64(f, key, val):
    write_string(f, key)
    f.write(struct.pack('<IQ', 10, val))

def write_kv_string(f, key, val):
    write_string(f, key)
    f.write(struct.pack('<I', 8))
    write_string(f, val)
