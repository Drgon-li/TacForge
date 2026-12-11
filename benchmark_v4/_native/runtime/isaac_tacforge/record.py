"""Immutable publication, explicit schema, native timestamps and source inventory."""
from pathlib import Path
import hashlib
import json
import os
import uuid
import importlib.metadata
import platform
import sys
import numpy as np
from .config import PROJECT

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def json_write(path, value):
    def convert(x):
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=convert) + "\n")

def source_inventory():
    return {str(p.relative_to(PROJECT)): sha(p) for base in (PROJECT / "runtime", PROJECT / "fem_pad") for p in sorted(base.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}

class Recorder:
    def __init__(self, output_root, plan, backend):
        output_root = Path(output_root).resolve()
        if not output_root.is_relative_to(PROJECT / "outputs"):
            raise ValueError("Development runs must be under remote project outputs")
        self.id = uuid.uuid4().hex
        self.final = output_root / self.id
        self.path = output_root / (".partial-" + self.id)
        self.path.mkdir(parents=True, exist_ok=False)
        self.source = source_inventory()
        versions={}
        for name in ("numpy","newton","warp-lang","isaacsim","mujoco","mujoco-warp"):
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:versions[name]=None
        self.meta = {"schema_version": "isaac-tacforge-native-1", "recording_state_snapshot_policy":"independent-copy-v2", "run_uuid": self.id,
                     "plan": plan, "backend": backend, "source_sha256": self.source,
                     "environment":{"python":sys.version,"platform":platform.platform(),"packages":versions},
                     "physics_acceptance": "PENDING_REVIEW", "formal_collection": False, "training_started": False}
        json_write(self.path / "run.json", self.meta)

    def finish(self, arrays, index, result, scene):
        for k, a in arrays.items():
            if np.issubdtype(np.asarray(a).dtype, np.number) and not np.isfinite(a).all():
                raise ValueError("Nonfinite native payload: " + k)
        if source_inventory() != self.source:
            raise RuntimeError("SDK source changed during run")
        np.savez_compressed(self.path / "native.npz", **arrays)
        json_write(self.path / "native_index.json", index)
        json_write(self.path / "scene.json", scene)
        json_write(self.path / "result.json", result)
        hashes = {p.name: sha(p) for p in sorted(self.path.iterdir()) if p.is_file()}
        json_write(self.path / "hashes.json", hashes)
        json_write(self.path / "COMPLETE.json", {"run_uuid": self.id, "execution_complete": True, "physics_acceptance": "PENDING_REVIEW"})
        if self.final.exists(): raise FileExistsError(self.final)
        os.rename(self.path, self.final)
        return self.final

    def fail(self, error):
        json_write(self.path / "FAILED.json", {"error": str(error), "run_uuid": self.id})

def read_run(path):
    root = Path(path).resolve()
    if not (root / "COMPLETE.json").is_file(): raise ValueError("Run not complete")
    for name, expected in json.loads((root / "hashes.json").read_text()).items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha(p) != expected: raise ValueError("Payload hash mismatch: " + name)
    if (root/"native_index.json").is_file():
        index=json.loads((root/"native_index.json").read_text())
        with np.load(root/"native.npz",allow_pickle=False) as payload:
            for k,field in index["fields"].items():
                if k not in payload or list(payload[k].shape)!=field["shape"] or str(payload[k].dtype)!=field["dtype"]:
                    raise ValueError("Native schema mismatch: "+k)
            if "contact_offsets" in payload:
                offsets=payload["contact_offsets"]
                if len(offsets)!=len(payload["time_s"])+1 or offsets[0]!=0 or np.any(np.diff(offsets)<0) or offsets[-1]!=len(payload["contact_element"]):raise ValueError("Invalid ragged contacts")
    return {"run": json.loads((root / "run.json").read_text()), "result": json.loads((root / "result.json").read_text()), "path": str(root)}
