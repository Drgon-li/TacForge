"""All source and asset paths belong to this relocatable V4 workspace."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ISAAC_PROJECT = ROOT / '_native'
ISAAC_RUNTIME = ISAAC_PROJECT / 'runtime'


def configure_isaac(method):
    profile = 'fem' if method == 'isaac_flex' else 'contact'
    loaded = sys.modules.get('isaac_tacforge')
    if loaded is not None:
        expected = ISAAC_RUNTIME / 'isaac_tacforge/__init__.py'
        if Path(loaded.__file__).resolve() != expected or os.environ.get('TACFORGE_V4_NATIVE_PROFILE') != profile:
            raise RuntimeError('Use a fresh process per backend profile')
    os.environ['TACFORGE_ISAAC_PROJECT'] = str(ISAAC_PROJECT)
    os.environ['TACFORGE_V4_NATIVE_PROFILE'] = profile
    if str(ISAAC_RUNTIME) not in sys.path:
        sys.path.insert(0, str(ISAAC_RUNTIME))
    return ISAAC_PROJECT


def owned_output(path):
    p = Path(path).expanduser().resolve()
    if not any(p.is_relative_to(ROOT/name) for name in ('outputs', 'datasets', 'reports')):
        raise ValueError('V4 output must be inside outputs/, datasets/ or reports/')
    if p.exists():
        raise FileExistsError('V4 never overwrites a previous output: '+str(p))
    return p
