from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import uuid
from typing import Any, Iterable
from benchmark_v4.data.scenario import canonical_json

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def hash_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()

def source_inventory(root: Path, relative_paths: Iterable[Path] | None=None) -> dict[str, str]:
    root = root.resolve()
    paths = relative_paths or (p.relative_to(root) for p in root.rglob('*') if p.is_file())
    inventory: dict[str, str] = {}
    for rel in sorted((Path(p) for p in paths)):
        if any((part in {'__pycache__', '.pytest_cache', 'build'} for part in rel.parts)):
            continue
        inventory[rel.as_posix()] = sha256_file(root / rel)
    return inventory

def merkle_hash(inventory: dict[str, str]) -> str:
    return hash_json(inventory)

def uuid7() -> str:
    """RFC 9562 UUIDv7 without a third-party dependency."""
    timestamp_ms = time.time_ns() // 1000000
    random = int.from_bytes(os.urandom(10), 'big')
    value = (timestamp_ms & (1 << 48) - 1) << 80
    value |= 7 << 76
    value |= random >> 68 << 64
    value |= 2 << 62
    value |= random & (1 << 62) - 1
    return str(uuid.UUID(int=value))

def environment_fingerprint(extra_packages: tuple[str, ...]=()) -> dict[str, Any]:
    packages: dict[str, str] = {}
    for name in ('numpy', 'mujoco', *extra_packages):
        try:
            module = __import__(name)
            packages[name] = str(getattr(module, '__version__', 'unknown'))
        except Exception:
            packages[name] = 'unavailable'
    record = {'platform': platform.system(), 'python': platform.python_version(),
              'machine': platform.machine(), 'packages': packages}
    record['fingerprint'] = hash_json(record)
    return record

def write_inventory(path: Path, inventory: dict[str, str]) -> None:
    path.write_text(json.dumps({'files': inventory, 'merkle_sha256': merkle_hash(inventory)}, indent=2) + '\n')
