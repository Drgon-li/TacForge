"""Lossless independent array blocks; exact NaN payloads and endianness survive.

XOR is along time, followed by byte-lane transposition and zlib. Every field
chooses the smaller of plain zlib and transformed zlib, never quantization.
The existing NPZ input is read-only. The decoder has a single array interface.
"""
import argparse
import json
from pathlib import Path
import struct
import time
import zlib
import numpy as np
from benchmark_v4.data.io import canonical, digest, file_hash, publish_bytes, publish_json
MAGIC = b'TFLC2\x00\x00\x00'
LEGACY_MAGIC = b'TFLC1\x00\x00\x00'
MAX_HEADER = 16 * 1024 * 1024

def encode(arrays):
    payload = bytearray()
    fields = {}
    for name, value in sorted(arrays.items()):
        a = np.asarray(value)
        if not a.flags.c_contiguous:
            a = np.ascontiguousarray(a)
        if a.dtype.hasobject or a.dtype.fields is not None:
            raise TypeError('object/structured arrays require an explicit schema')
        raw = a.tobytes(order='C')
        compressed = zlib.compress(raw, 6)
        codec = 'zlib'
        if a.ndim and a.shape[0] and a.size:
            bytes_ = a.view(np.uint8).reshape(a.shape[0], -1)
            delta = bytes_.copy()
            delta[1:] = np.bitwise_xor(bytes_[1:], bytes_[:-1])
            shuffled = delta.reshape(-1, a.dtype.itemsize).T.copy().tobytes()
            candidate = zlib.compress(shuffled, 6)
            if len(candidate) < len(compressed):
                compressed, codec = (candidate, 'time_xor_byte_shuffle_zlib')
        fields[name] = dict(shape=list(a.shape), dtype=a.dtype.str, order='C', codec=codec, offset=len(payload), size=len(compressed), raw_size=len(raw), decoded_sha256=digest(raw), encoded_sha256=digest(compressed))
        payload.extend(compressed)
    header = canonical(dict(schema='tacforge.lossless_block.v1', fields=fields))
    return MAGIC + struct.pack('<Q', len(header)) + bytes.fromhex(digest(header)) + header + payload

def decode(blob, fields=None, max_raw_bytes=4 * 1024 ** 3):
    if blob[:8] not in (MAGIC, LEGACY_MAGIC) or len(blob) < 16:
        raise ValueError('invalid codec magic')
    n = struct.unpack('<Q', blob[8:16])[0]
    start_header = 48 if blob[:8] == MAGIC else 16
    if n > MAX_HEADER or start_header + n > len(blob):
        raise ValueError('invalid header length')
    header = blob[start_header:start_header + n]
    if start_header == 48 and digest(header) != bytes(blob[16:48]).hex():
        raise ValueError('corrupt block metadata')
    meta = json.loads(header)
    if meta['schema'] != 'tacforge.lossless_block.v1':
        raise ValueError('unsupported codec schema')
    data = memoryview(blob)[start_header + n:]
    wanted = set(meta['fields'] if fields is None else fields)
    if not wanted <= meta['fields'].keys():
        raise KeyError(wanted - meta['fields'].keys())
    out = {}
    total = 0
    for name, m in meta['fields'].items():
        dtype = np.dtype(m['dtype'])
        if dtype.hasobject or dtype.fields is not None:
            raise ValueError('unsupported dtype')
        size = dtype.itemsize
        for d in m['shape']:
            if not isinstance(d, int) or d < 0:
                raise ValueError('invalid shape')
            size *= d
        total += size
        if size != m['raw_size'] or total > max_raw_bytes:
            raise ValueError('decoded size exceeds declaration or limit')
        start, end = (m['offset'], m['offset'] + m['size'])
        if start < 0 or end > len(data) or end < start:
            raise ValueError('invalid payload range')
        if name not in wanted:
            continue
        compressed = bytes(data[start:end])
        if digest(compressed) != m['encoded_sha256']:
            raise ValueError('corrupt compressed field: ' + name)
        obj = zlib.decompressobj()
        raw = obj.decompress(compressed, size + 1)
        if len(raw) != size or not obj.eof or obj.unused_data:
            raise ValueError('incorrect decompressed length')
        if m['codec'] == 'time_xor_byte_shuffle_zlib':
            b = np.frombuffer(raw, np.uint8).reshape(dtype.itemsize, -1).T.copy()
            b = b.reshape(m['shape'][0], -1)
            np.bitwise_xor.accumulate(b, axis=0, out=b)
            raw = b.tobytes()
        elif m['codec'] != 'zlib':
            raise ValueError('unsupported field codec')
        if digest(raw) != m['decoded_sha256']:
            raise ValueError('corrupt decoded field: ' + name)
        out[name] = np.frombuffer(raw, dtype).reshape(m['shape']).copy()
    return out

def read_arrays(path, fields=None):
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in (f.files if fields is None else fields)}
    return decode(path.read_bytes(), fields)

def convert_file(source, destination):
    start = time.perf_counter()
    arrays = read_arrays(source)
    begin = time.perf_counter()
    blob = encode(arrays)
    encode_s = time.perf_counter() - begin
    begin = time.perf_counter()
    restored = decode(blob)
    decode_s = time.perf_counter() - begin
    for k, a in arrays.items():
        b = restored[k]
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise AssertionError('lossless round-trip failed: ' + k)
    publish_bytes(destination, blob)
    return dict(source=str(source), destination=str(destination), fields=len(arrays), source_sha256=file_hash(source), encoded_sha256=digest(blob), source_bytes=Path(source).stat().st_size, encoded_bytes=len(blob), raw_array_bytes=sum((a.nbytes for a in arrays.values())), encode_s=encode_s, decode_s=decode_s, wall_s=time.perf_counter() - start, bitwise_equal=True, changes_precision=False)
