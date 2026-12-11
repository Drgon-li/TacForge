"""Content addressing and exclusive, durable publication primitives."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import math

def digest(data):
    return hashlib.sha256(data).hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def fingerprint(value):
    return digest(canonical(value))

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def publish_bytes(path, data):
    """Atomic no-replace publication, including concurrent writers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.partial-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        os.unlink(temp)

def publish_json(path, value):
    publish_bytes(path, canonical(value) + b'\n')

def directory_bytes(path):
    return sum((p.stat().st_size for p in Path(path).rglob('*') if p.is_file() and (not p.is_symlink())))

def diagnostic_json(value):
    """JSON-safe view of failed reports, with every nonfinite path recorded.

    Original report bytes remain untouched. This is for evidence display, never
    numeric raw or training arrays. Nonfinite values are not converted to zero.
    """
    invalid = {}

    def walk(x, path):
        if isinstance(x, float) and (not math.isfinite(x)):
            invalid[path] = repr(x)
            return None
        if isinstance(x, dict):
            return {k: walk(v, path + '/' + str(k)) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v, path + '/' + str(i)) for i, v in enumerate(x)]
        return x
    return (walk(value, ''), invalid)
