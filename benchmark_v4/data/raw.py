from __future__ import annotations
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
from typing import Any
import numpy as np
from benchmark_v4.data.provenance import sha256_file

@dataclass
class ImmutableRawWriter:
    output_root: Path
    scenario_fingerprint: str
    method_id: str
    run_uuid: str

    def __post_init__(self) -> None:
        self.output_root = Path(self.output_root)
        parent = self.output_root / 'raw' / self.scenario_fingerprint / self.method_id
        self.final_dir = parent / self.run_uuid
        self.staging_dir = parent / f'.{self.run_uuid}.partial'
        if self.final_dir.exists() or self.staging_dir.exists():
            raise FileExistsError(f'run already exists: {self.run_uuid}')
        (self.staging_dir / 'native').mkdir(parents=True)
        (self.staging_dir / 'logs').mkdir()
        self._published = False

    def json(self, relative: str, value: Any) -> Path:
        self._ensure_open()
        if relative == 'config.json':
            value = dict(value, benchmark_version=4, benchmark_namespace='benchmark_v4')
        target = self.staging_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
        return target

    def npz(self, relative: str, **arrays: np.ndarray) -> Path:
        self._ensure_open()
        target = self.staging_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        for name, array in arrays.items():
            if not isinstance(array, np.ndarray):
                raise TypeError(f'{name} is not ndarray')
        np.savez_compressed(target, **arrays)
        return target

    def log(self, name: str, text: str) -> Path:
        return self.json(f'logs/{name}.json', {'text': text})

    def publish(self, complete: dict[str, Any]) -> Path:
        self._ensure_open()
        if (self.staging_dir / 'COMPLETE.json').exists():
            raise FileExistsError('COMPLETE.json already exists')
        hashes = {}
        for path in sorted(self.staging_dir.rglob('*')):
            if path.is_file() and path.name not in {'hashes.json', 'COMPLETE.json'}:
                hashes[path.relative_to(self.staging_dir).as_posix()] = sha256_file(path)
        self.json('hashes.json', {'algorithm': 'sha256', 'files': hashes})
        self.json('COMPLETE.json', complete | {'immutable': True})
        os.rename(self.staging_dir, self.final_dir)
        self._published = True
        return self.final_dir

    def preserve_failure(self, error: dict[str, Any]) -> Path:
        self._ensure_open()
        self.json('FAILED.json', error)
        target = self.staging_dir.with_name(self.run_uuid)
        os.rename(self.staging_dir, target)
        self.final_dir = target
        self._published = True
        return target

    def abort(self) -> None:
        if not self._published and self.staging_dir.exists():
            shutil.rmtree(self.staging_dir)

    def _ensure_open(self) -> None:
        if self._published:
            raise RuntimeError('raw run is immutable after publication')
