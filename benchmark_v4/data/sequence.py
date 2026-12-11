"""Immutable 40-frame sequences with content-addressed fixed references.

The manifest is the ordering authority. Decoding validates a block hash before
returning any array; missing blocks, reordered ranges and truncated tails fail.
"""
import json
from pathlib import Path
import numpy as np
from benchmark_v4.data.codec import encode, read_arrays
from benchmark_v4.data.io import digest, file_hash, publish_bytes, publish_json

class SequenceWriter:

    def __init__(self, root, reference=None, metadata=None):
        self.root = Path(root)
        self.blocks = []
        self.frames = 0
        self.schema = None
        self.reference = None
        self.metadata = metadata or {}
        if reference is not None:
            blob = encode(reference)
            h = digest(blob)
            p = self.root.parent / 'references' / (h + '.tfc')
            try:
                publish_bytes(p, blob)
            except FileExistsError:
                if file_hash(p) != h:
                    raise ValueError('reference hash collision/corruption')
            self.reference = dict(path=str(p.resolve()), sha256=h, stored_once=True)

    def append(self, arrays):
        arrays = {k: np.asarray(v) for k, v in arrays.items()}
        sizes = {a.shape[0] for a in arrays.values() if a.ndim}
        if len(sizes) != 1 or any((a.ndim == 0 for a in arrays.values())):
            raise ValueError('time fields require equal leading lengths')
        n = next(iter(sizes))
        if not 1 <= n <= 40:
            raise ValueError('block must contain 1 to 40 frames')
        if self.blocks and self.blocks[-1]['frames'] != 40:
            raise ValueError('short block is final')
        schema = {k: dict(dtype=a.dtype.str, shape_tail=list(a.shape[1:])) for k, a in arrays.items()}
        if self.schema is not None and self.schema != schema:
            raise ValueError('field schema changed')
        self.schema = schema
        blob = encode(arrays)
        p = self.root / f'block_{len(self.blocks):06d}.tfc'
        publish_bytes(p, blob)
        self.blocks.append(dict(path=p.name, start=self.frames, frames=n, bytes=len(blob), sha256=digest(blob)))
        self.frames += n

    def finish(self):
        if not self.blocks:
            raise ValueError('empty sequence')
        manifest = dict(schema='tacforge.sequence.v1', block_frames=40, total_frames=self.frames, fields=self.schema, blocks=self.blocks, reference=self.reference, metadata=self.metadata)
        publish_json(self.root / 'manifest.json', manifest)
        return manifest

class SequenceReader:

    def __init__(self, manifest):
        self.path = Path(manifest)
        self.m = json.loads(self.path.read_text())
        cursor = 0
        seen = set()
        self.block_root = Path(self.m.get('block_root', self.path.parent))
        if self.m['schema'] != 'tacforge.sequence.v1':
            raise ValueError('sequence version')
        for i, b in enumerate(self.m['blocks']):
            if b['start'] != cursor or b['path'] in seen:
                raise ValueError('missing/reordered/duplicate block range')
            p = Path(b['path'])
            if p.name != b['path']:
                raise ValueError('block must be local to manifest')
            if not 1 <= b['frames'] <= 40 or (i + 1 < len(self.m['blocks']) and b['frames'] != 40):
                raise ValueError('invalid frame count')
            f = self.block_root / p
            if not f.is_file() or f.stat().st_size != b['bytes']:
                raise ValueError('missing/truncated block')
            seen.add(b['path'])
            cursor += b['frames']
        if cursor != self.m['total_frames']:
            raise ValueError('incomplete sequence')

    def block(self, index, fields=None):
        b = self.m['blocks'][index]
        p = self.block_root / b['path']
        if file_hash(p) != b['sha256']:
            raise ValueError('block hash mismatch')
        a = read_arrays(p, fields)
        for k, v in a.items():
            spec = self.m['fields'][k]
            if v.dtype.str != spec['dtype'] or list(v.shape) != [b['frames'], *spec['shape_tail']]:
                raise ValueError('decoded schema mismatch')
        return a

    def reference(self):
        r = self.m['reference']
        if r is None:
            return None
        if file_hash(r['path']) != r['sha256']:
            raise ValueError('reference hash mismatch')
        return read_arrays(r['path'])

    def frames(self, start, stop, fields=None):
        if not 0 <= start < stop <= self.m['total_frames']:
            raise IndexError('frame range')
        parts = {}
        for i, b in enumerate(self.m['blocks']):
            lo = max(start, b['start'])
            hi = min(stop, b['start'] + b['frames'])
            if lo >= hi:
                continue
            for k, v in self.block(i, fields).items():
                parts.setdefault(k, []).append(v[lo - b['start']:hi - b['start']])
        return {k: np.concatenate(v, dtype=v[0].dtype) for k, v in parts.items()}
