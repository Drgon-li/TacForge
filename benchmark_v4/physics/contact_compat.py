"""Isolated, source-locked MJWarp shallow-contact compatibility experiment.

Does not edit the installed package. The EPA face rejection compares a squared
distance in m^2. The pinned upstream 1e-10 threshold excludes faces within 10 um
of the origin. This adapter uses 1e-16 m^2 (10 nm), for millimetre tactile scenes.
Admission requires frozen-pose and dynamic comparisons; this is not a library
upgrade and does not alter CCD tolerance, friction, or constraint equations.
"""
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
import sysconfig
SOURCE_SHA256 = 'b91673337448db07a7e4ccda665d652a4eb84c2b9a770ed3b59d72c8818360b7'
TARGET = 'mujoco_warp._src.collision_gjk'

def install(root):
    if TARGET in sys.modules:
        raise RuntimeError('Install contact compatibility before importing Newton/MJWarp')
    source = Path(sysconfig.get_path('purelib')) / 'mujoco_warp/_src/collision_gjk.py'
    original = source.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Unreviewed MJWarp source; refusing automatic compatibility edit')
    text = original.decode()
    assert text.count('MIN_DIST = 1e-10') == 1
    text = text.replace('MIN_DIST = 1e-10', 'MIN_DIST = 1e-16')
    digest = hashlib.sha256(text.encode()).hexdigest()
    folder = Path(root) / digest
    folder.mkdir(parents=True, exist_ok=True)
    patched = folder / 'collision_gjk.py'
    if patched.exists():
        assert patched.read_text() == text
    else:
        patched.write_text(text)

    class Finder(importlib.abc.MetaPathFinder):

        def find_spec(self, fullname, path=None, target=None):
            if fullname == TARGET:
                return importlib.util.spec_from_file_location(fullname, patched)
            return None
    sys.meta_path.insert(0, Finder())
    import warp as wp
    wp.config.kernel_cache_dir = str(folder / 'warp_cache')
    receipt = dict(module=TARGET, installed_source=str(source), source_sha256=SOURCE_SHA256, loaded_source=str(patched), patched_sha256=digest, parameter='EPA initial face squared-distance floor', unit='m^2', old=1e-10, new=1e-16, installed_environment_modified=False)
    (folder / 'compatibility.json').write_text(json.dumps(receipt, indent=2))
    return receipt
