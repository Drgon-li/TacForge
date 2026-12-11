"""Private source-locked runtime; select a profile before first import."""
import os
from pathlib import Path
_here=Path(__file__).resolve().parent
__path__=([str(_here/'_fem')] if os.environ.get('TACFORGE_V4_NATIVE_PROFILE')=='fem' else [])+[str(_here)]
